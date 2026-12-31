//! UTF-8 source tokenization, symbol storage, and reader-surface metadata for Faber.
//!
//! [`lex`] and [`lex_with_locale_pack`] accept one source body and return an
//! owned [`LexResult`]: source-ordered tokens ending in EOF, their matching
//! [`Interner`], lexical errors, non-fatal advisories, and keyword/type identity
//! side tables. The caller supplies already-loaded text, strips frontmatter if
//! needed, and must keep the body within `u32::MAX` bytes for span coordinates;
//! the lexer entry points do not enforce that length limit.
//!
//! `scan.rs` owns token recognition and recovery, `cursor.rs` tracks UTF-8 byte
//! boundaries, `token.rs` defines token data, and `keywords.rs` owns the canonical
//! Latin keyword registry. The public literal modules decode payloads; delimiter
//! recognition stays in the scanner. Reader-pack loading and grammar decisions
//! live downstream, not here. The `radix` facade re-exports this crate as `lexer`.
//!
//! Spans address the original source bytes. Identifier symbols use NFKC-normalized
//! text; literal and comment payloads are interned without normalization. All
//! symbols must remain paired with the producing interner. Keyword words still
//! lex as identifiers: recorded Latin keys let the parser claim grammar slots
//! without replacing localized identifier payloads with canonical Latin text.
//!
//! Scanning continues after malformed tokens where recovery permits, collecting
//! [`LexError`] data and often `TokenKind::Error` tokens; every completed run
//! appends EOF even with errors. A token stream's presence is not acceptance.
//! `radix-parser` consumes the result and refuses syntax construction on lexical
//! errors; semantic analysis and HIR production follow parsing. Advisories do
//! not make [`LexResult::success`] false. The lexer returns diagnostics as data,
//! performs no file or process operations, and owns no global symbol table.

/// Canonical reader-pack identity for the rational type word.
pub const RATIONAL_TYPE_KEY: &str = "rationalis";

/// Retired binding keywords across locales, shared by parser recovery and semantic resolution.
pub const RETIRED_VAR_WORDS: &[&str] = &["var", "متغير", "चर", "แปร", "biến", "变量", "變值"];

mod confusables;
mod confusables_table;
mod cursor;
mod foreign_surfaces;
mod glyphs;
mod keywords;
mod scan;
mod token;

/// Single-quoted ASCII payload decoding and validation; delimiter scanning stays in the lexer.
pub mod ascii_literal;
/// Pipe-delimited hexadecimal payload decoding; returns bytes rather than assigning a type.
pub mod byte_literal;
/// Text payload escape decoding and delimiter-specific escape validation.
pub mod string_literal;

#[cfg(test)]
#[path = "regex_literal_census_test.rs"]
mod regex_literal_census_tests;

#[cfg(test)]
#[path = "range_word_census_test.rs"]
mod range_word_census_tests;

#[cfg(test)]
#[path = "bidi_test.rs"]
mod bidi_tests;

#[cfg(test)]
#[path = "script_advisory_test.rs"]
mod script_advisory_tests;

use std::collections::HashMap;

/// UTS #39 confusable-skeleton computation for identifier security checks.
pub use confusables::confusable_skeleton;
/// Unicode Security Mechanisms version corresponding to the confusable-skeleton table.
pub use confusables_table::UNICODE_SECURITY_VERSION;
/// Installed non-Latin pack surface tables for symmetric cross-locale sealing diagnostics.
pub use foreign_surfaces::{
    FOREIGN_IMPORT_FIELD_SURFACES, FOREIGN_KEYWORD_SURFACES, FOREIGN_TYPE_SURFACES,
    lookup_foreign_import_field_surfaces, lookup_foreign_keyword_surfaces,
    lookup_foreign_type_surfaces, retired_carrier_type_keyword, retired_int_type_word,
};
/// Unified deprecated/retired operator glyph table and edition classifier.
pub use glyphs::{
    CanonicalGlyphToken, DEPRECATED_GLYPHS, DeprecatedGlyphSpec, GlyphLexAction, LexAdvisory,
    OPERATOR_GLYPHS, classify_deprecated_glyph, lookup_deprecated_glyph, lookup_retired_glyph_spec,
};
/// Canonical keyword metadata and queries, defined in `keywords.rs`.
pub use keywords::{
    FOREIGN_ANNOTATION_FAMILY_SURFACES, FOREIGN_ANNOTATION_FIELD_SURFACES,
    FOREIGN_ANNOTATION_FUNCTIO_SURFACES, FOREIGN_ANNOTATION_VALUE_SURFACES, KeywordGroupSpec,
    KeywordId, KeywordKind, KeywordOwner, KeywordScope, KeywordSpec, is_retired_nan_value_spelling,
    keyword_allowed_as_ident, keyword_group_specs, keyword_specs, keyword_spelling_for_token,
    keyword_token_kind, lookup_foreign_annotation_family_surface,
    lookup_foreign_annotation_field_surface, lookup_foreign_annotation_surface,
    lookup_foreign_annotation_value_surface, lookup_keyword_spec, lookup_keyword_spec_by_id,
};
/// Language edition identity from `radix-diagnostics`.
pub use radix_diagnostics::Edition;
/// Stable issue facts emitted by the scanner for specific lexical failures.
pub use scan::{HOMOGLYPH_ISSUE, INLINE_COMMENT_ISSUE, is_trojan_bidi_control};
/// Stateful scanner and symbol table, defined in `scan.rs`.
pub use scan::{Interner, Lexer};
/// Token vocabulary and source-coordinate data, defined or re-exported in `token.rs`.
pub use token::{MathAtom, Span, Symbol, Token, TokenKind};

/// Parser keyword-claim policy selected for one lexer run.
///
/// Recorded reader keys take precedence in both modes. Registry-direct mode
/// also lets the parser try an unrecorded identifier's normalized spelling as
/// a Latin registry key, which covers tokenless rows. Pack-authoritative mode
/// admits only recorded keys, preventing undeclared Latin spellings from
/// claiming keyword slots. Neither mode reserves words during scanning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordSurfaceMode {
    /// `la` pack or no pack: parser claims by registry identity, with a
    /// normalized identifier-spelling fallback for unrecorded keys.
    RegistryDirect,
    /// Non-`la` reader pack: only pack-declared spellings (recorded latin
    /// keys) claim grammar/owner keyword slots.
    PackAuthoritative,
}

impl KeywordSurfaceMode {
    /// Derive the effective surface from an active pack id.
    ///
    /// `la` is the identity surface (registry-direct); any other pack id,
    /// including an empty or unknown id, is pack-authoritative. Matching is
    /// case-sensitive. `None` selects plain Latin; no pack validation occurs.
    #[must_use]
    pub fn from_pack_id(pack_id: Option<&str>) -> Self {
        match pack_id {
            None | Some("la") => KeywordSurfaceMode::RegistryDirect,
            Some(_) => KeywordSurfaceMode::PackAuthoritative,
        }
    }
}

// =============================================================================
// PUBLIC API
// =============================================================================

/// Lex one loaded Faber source body using the canonical Latin keyword surface.
///
/// Supply at most `u32::MAX` UTF-8 bytes; this entry point does not check the
/// span-size limit or remove frontmatter. Output owns its tokens and strings,
/// so it does not borrow `source`. Preserve the returned interner alongside
/// tokens and identity tables when passing them to `radix-parser`.
///
/// Malformed tokens collect errors in [`LexResult::errors`] rather than returning
/// early; the stream still ends in EOF. This does not validate every literal
/// payload, parse syntax, or establish semantic acceptance. No files are read.
#[must_use]
pub fn lex(source: &str) -> LexResult {
    Lexer::new(source).lex()
}

/// Lex one loaded source body with keyword and type spellings from `pack`.
///
/// Has the source-size, ownership, and recovery contract of [`lex`], but records
/// pack-declared identities and reverse spellings for parser locale checks.
/// The exact pack id selects [`KeywordSurfaceMode`]; the pack is neither loaded
/// nor validated here. Output borrows neither the source nor the pack.
///
/// The scanner queries [`KeywordPack::keyword_latin_key`] for keyword claims;
/// implementing only the token-kind lookup does not activate those claims.
/// Suggestions and mixed-script advisories remain non-fatal.
/// Lexer-level options controlling language edition during tokenization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LexOptions {
    /// Active Faber language edition for edition-gated lexical recognition.
    pub edition: radix_diagnostics::Edition,
}

/// Lex one loaded Faber source body with an optional reader pack and explicit [`LexOptions`].
#[must_use]
pub fn lex_with_options(
    source: &str,
    pack: Option<&dyn KeywordPack>,
    options: LexOptions,
) -> LexResult {
    let mut lexer = Lexer::new(source).with_edition(options.edition);
    if let Some(pack) = pack {
        lexer = lexer.with_locale_pack(pack);
    }
    lexer.lex()
}

pub fn lex_with_locale_pack(source: &str, pack: &dyn KeywordPack) -> LexResult {
    Lexer::new(source).with_locale_pack(pack).lex()
}

/// Canonical Latin method keys of the math functions that also read as prefix
/// words (`sin x`): the circular and hyperbolic functions and their inverses,
/// the exponential and natural logarithm, the absolute value, and the logistic
/// activation `sigmoid`.
///
/// The reader spelling of each is the pack's method spelling for that key
/// ([`KeywordPack::intrinsic_spelling`]), so the prefix word and the method
/// always agree. The set is closed: a new prefix word needs a ruling.
pub const MATH_PREFIX_KEYS: [&str; 17] = [
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "exp", "ln", "abs", "sigmoid", "rsqrt",
];

/// Closed set of prefix-claimed statement words. Together with [`MATH_PREFIX_KEYS`],
/// this is the built-in word list; a new prefix-claimed word needs a ruling.
pub const OUTPUT_STATEMENT_KEYS: [&str; 4] = ["nota", "vide", "mone", "scribe"];

/// Canonical Latin field key for the `@ nondum` explanation slot.
///
/// Not a keyword row in [`KEYWORD_SPECS`](crate::keyword_specs), so the Latin Zone
/// crate owns this spelling for syntax-level annotation key resolution.
pub const ANNOTATION_FIELD_RATIO: &str = "ratio";
/// Canonical Latin key for the `@ faber obsoletum` retirement-edition slot (`en`: `retired`).
pub const ANNOTATION_FIELD_FINIS: &str = "finis";

/// Canonical Latin field key for the `@ verte` template slot.
///
/// Not a keyword row in [`KEYWORD_SPECS`](crate::keyword_specs), so the Latin Zone
/// crate owns this spelling for syntax-level annotation key resolution.
pub const ANNOTATION_FIELD_FORMA: &str = "forma";

/// Canonical Latin field key for the `@ verte` rename-method slot.
///
/// Not a keyword row in [`KEYWORD_SPECS`](crate::keyword_specs), so the Latin Zone
/// crate owns this spelling for syntax-level annotation key resolution.
pub const ANNOTATION_FIELD_METHODUS: &str = "methodus";

/// Reader-pack lookup interface, independent of pack loading and semantic types.
///
/// `LocalePack` in `radix-semantic` implements this boundary. The scanner sends
/// NFKC-normalized identifier text to forward lookups; implementations must
/// index spellings compatibly and return canonical Latin identities, including
/// tokenless keyword rows. Ordinary identifier payloads keep their reader spelling.
/// Reverse lookups describe the declared surface for diagnostics, not acceptance
/// fallbacks. Lookup consistency and registry membership are the provider's
/// responsibility: lexing does not validate a pack or catch panics in its hooks.
pub trait KeywordPack {
    /// Borrow the pack id copied into suggestions and used to select keyword policy.
    ///
    /// Exactly `la` selects registry-direct claims; every other id selects
    /// pack-authoritative claims. This interface imposes no id validation.
    fn pack_id(&self) -> &str;

    /// Look up a normalized pack spelling's keyword token identity.
    ///
    /// `None` means no token identity: the spelling may still name a tokenless
    /// keyword through [`Self::keyword_latin_key`]. The current scanner does
    /// not call this hook; it records Latin keys instead of emitting keyword tokens.
    fn keyword_token_kind(&self, text: &str) -> Option<TokenKind>;

    /// Borrow the canonical Latin keyword key for a normalized reader spelling.
    ///
    /// Include both token-bearing and tokenless registry rows. The scanner
    /// copies a returned key into its parser-facing side table, without
    /// rewriting the identifier symbol. `None` (the default) means undeclared
    /// and cannot claim a slot under pack-authoritative policy.
    fn keyword_latin_key(&self, _text: &str) -> Option<&str> {
        None
    }

    /// Borrow the pack's declared diagnostic spelling for a Latin keyword key.
    ///
    /// The lexer queries every registry row at activation and copies present
    /// spellings into the reverse map. `None` (the default) omits the row; parser
    /// diagnostics can then fall back to Latin. Omission does not itself enable
    /// acceptance of that Latin spelling.
    fn keyword_spelling(&self, _latin_key: &str) -> Option<&str> {
        None
    }

    /// Borrow the pack's method spelling for a canonical intrinsic key.
    ///
    /// The lexer queries it for each of [`MATH_PREFIX_KEYS`] at activation so
    /// the parser can read the same spelling as a prefix word. `None` (the
    /// default) means no row: the canonical key reads as itself, as a method
    /// name without a row does.
    fn intrinsic_spelling(&self, _latin_key: &str) -> Option<&str> {
        None
    }

    /// Borrow the Latin type key for an exact normalized pack type spelling.
    ///
    /// `None` (the default) means no declared type identity. The lexer records
    /// present keys for parser-owned type slots, leaving ordinary identifier
    /// symbols unchanged. Type-registry validity is not checked by this crate.
    fn type_latin_key(&self, _text: &str) -> Option<&str> {
        None
    }

    /// Owned diagnostic rows `(Latin type identity, declared spelling)`.
    ///
    /// The lexer has no type registry to enumerate, so the pack supplies the
    /// reverse view of its type lookups. Empty (the default) means no declared
    /// reverse surfaces. With unique identities, row order is immaterial; if
    /// identities repeat, the later row wins when the lexer builds its map.
    fn type_surfaces(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Whether parser type checks may allow an explicit Latin type fallback.
    ///
    /// Defaults to `false`. This does not relax keyword claiming or insert type
    /// rows; the lexer copies the flag for the parser's wrong-locale type check.
    fn has_latin_fallback(&self) -> bool {
        false
    }

    /// Suggest an owned canonical reader spelling for an accent/width variant.
    ///
    /// `None` means no suggestion. The scanner calls this only when neither a
    /// keyword nor a type lookup declared the spelling. A suggestion records an
    /// advisory; it never changes the token or authorizes a keyword claim.
    fn keyword_suggestion(&self, text: &str) -> Option<String>;

    /// Look up a deprecated keyword spelling (NFKC-normalized) and its active replacement.
    ///
    /// Defaults to `None`. When `Some`, the scanner records the canonical Latin keyword key
    /// so the parser still recognizes the grammar slot, while attaching deprecation metadata
    /// so the parser emits a localized diagnostic and fix-it at the exact claimed span.
    fn deprecated_keyword_spelling(&self, _text: &str) -> Option<DeprecatedSpellingEntry> {
        None
    }

    /// Look up a deprecated type spelling (NFKC-normalized) and its active replacement.
    ///
    /// Defaults to `None`. When `Some`, the scanner records the canonical Latin type key
    /// so type slots still parse cleanly while emitting a localized diagnostic and fix-it.
    fn deprecated_type_spelling(&self, _text: &str) -> Option<DeprecatedSpellingEntry> {
        None
    }
}

/// Metadata for one deprecated reader-locale spelling recognized during lexing/parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeprecatedSpellingEntry {
    /// Canonical Latin registry key (for example `"gregatim"` or `"textus"`).
    pub key: String,

    /// Active replacement spelling derived from the file's active `LocalePack`.
    pub replacement: String,

    /// Edition at which this deprecated spelling becomes a hard error, or `None` if warn-only.
    pub retired: Option<radix_diagnostics::Edition>,
}

/// Which reader-pack table owned a deprecated spelling use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeprecatedSpellingUseKind {
    /// Deprecated `[deprecated.*.keywords]` spelling claimed in a keyword slot.
    Keyword,
    /// Deprecated `[deprecated.*.types]` spelling claimed in a type slot.
    Type,
}

impl DeprecatedSpellingUseKind {
    /// Stable diagnostic `kind` fact for template rendering.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Type => "type",
        }
    }
}

/// One claimed source occurrence of a deprecated keyword or type spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeprecatedSpellingUse {
    /// Table category (`keyword` or `type`).
    pub kind: DeprecatedSpellingUseKind,

    /// Deprecated source spelling written by the user.
    pub alias: String,

    /// Canonical Latin registry key resolved by the pack.
    pub key: String,

    /// Active replacement spelling in the file's active `LocalePack`.
    pub replacement: String,

    /// Edition at which this spelling becomes a hard error, or `None` if warn-only.
    pub retired: Option<radix_diagnostics::Edition>,

    /// Exact byte span of the deprecated token in source (target for `TextEdit`).
    pub span: Span,
}

// =============================================================================
// TYPES
// =============================================================================

/// Owned products of one completed lexer run, including failed runs.
///
/// Tokens end in EOF even when errors are present. Keep them with this interner
/// and the reader side tables: symbols are local indices, not persistent source
/// identities. `radix-parser` refuses syntax construction if `errors` is nonempty;
/// consumers can still inspect failed tokens. Advisories do not imply failure.
pub struct LexResult {
    /// Original source used for physical-line parser decisions.
    pub source: String,
    /// Source-ordered tokens, including retained trivia and one terminal [`TokenKind::Eof`].
    ///
    /// Empty source still yields EOF; recovery may leave error or partial-literal tokens.
    pub tokens: Vec<Token>,

    /// Lexical failures in encounter order; empty means no lexical error was reported.
    ///
    /// Not a complete literal-payload or semantic validation result.
    pub errors: Vec<LexError>,

    /// Encounter-ordered reader-spelling suggestions; empty means none were recorded.
    ///
    /// These do not affect [`LexResult::success`] or replace identifier payloads.
    pub locale_suggestions: Vec<LocaleSuggestion>,

    /// Encounter-ordered mixed-script identifier advisories, possibly empty.
    ///
    /// Each occurrence can produce an entry; these do not affect [`LexResult::success`].
    pub mixed_script_advisories: Vec<MixedScriptAdvisory>,

    /// Encounter-ordered non-fatal lexical advisories (such as pre-retirement deprecated glyphs).
    pub advisories: Vec<LexAdvisory>,

    /// Encountered normalized identifier spelling → Latin keyword registry key.
    ///
    /// Without a pack, only token-bearing rows are recorded; with a pack, its
    /// forward lookup may also record tokenless rows. Absence is not necessarily
    /// an unknown keyword: registry-direct mode permits a parser fallback.
    pub reader_keyword_latin_keys: HashMap<String, String>,

    /// Reader spelling → canonical key of a math prefix word ([`MATH_PREFIX_KEYS`]).
    ///
    /// Without a pack the Latin keys read as themselves; with a pack only its
    /// method spellings do. The parser treats these as words only in a unary
    /// operand slot; everywhere else they stay ordinary identifiers.
    pub reader_math_prefix_keys: HashMap<String, &'static str>,

    /// Latin keyword key → declared reader spelling for diagnostic rendering.
    ///
    /// Populated from pack reverse lookups, not just encountered words. Empty
    /// without a pack; omitted keys can fall back to Latin in parser diagnostics.
    pub reader_keyword_surfaces: HashMap<String, String>,

    /// Encountered normalized identifier spelling → pack-declared Latin type key.
    ///
    /// Empty without a pack. A missing entry is not a type error here: type
    /// recognition and locale enforcement belong to parser type slots.
    pub reader_type_latin_keys: HashMap<String, String>,

    /// Latin type key → pack-declared diagnostic spelling, independent of occurrence.
    ///
    /// Built from [`KeywordPack::type_surfaces`], not by inverting encountered
    /// words. Empty without a pack; aliases need not appear in this reverse view.
    pub reader_type_surfaces: HashMap<String, String>,

    /// Encountered NFKC-normalized deprecated keyword spelling → deprecation entry.
    pub reader_deprecated_keywords: HashMap<String, DeprecatedSpellingEntry>,

    /// Encountered NFKC-normalized deprecated type spelling → deprecation entry.
    pub reader_deprecated_types: HashMap<String, DeprecatedSpellingEntry>,

    /// Active pack's explicit Latin type-fallback flag; `false` without a pack.
    ///
    /// Does not override the separate keyword-claim policy.
    pub has_latin_fallback: bool,

    /// Active code reader pack ID, or `None` for direct Latin-registry lexing.
    ///
    /// Kept independently of keyword-claim policy so diagnostics can be reader-specific
    /// without changing which spellings the pack admits. This is not the diagnostics locale.
    pub reader_pack_id: Option<String>,

    /// Parser keyword-claim policy derived from the pack id, registry-direct without a pack.
    pub keyword_surface: KeywordSurfaceMode,

    /// Authored source spellings for non-plain integer literals, keyed by
    /// `(span.start, span.end)`: radix-prefixed or underscore-separated
    /// `TokenKind::Integer` tokens, and every `TokenKind::BigInteger` token.
    pub authored_int_spellings: HashMap<(u32, u32), Symbol>,

    /// Matching symbol table for identifier, literal, and comment payloads in `tokens`.
    ///
    /// Identifier text is NFKC-normalized; raw payloads are not. Retain original
    /// source separately if token spans must recover exact authored spelling.
    pub interner: Interner,
}

impl LexResult {
    /// Whether no lexical errors were reported, ignoring both advisory lists.
    ///
    /// This does not prove syntax acceptance, literal decoding, typing, or target support.
    #[must_use]
    pub fn success(&self) -> bool {
        self.errors.is_empty()
    }
}

// =============================================================================
// ERRORS
// =============================================================================

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

/// Lexical failure categories defined in `radix-diagnostics` to avoid a dependency cycle.
///
/// Use with [`LexError`] for source coordinates and named diagnostic arguments.
pub use radix_diagnostics::LexErrorKind;

/// One lexical diagnostic with a source span and named template facts.
///
/// The lexer records errors at the point where tokenization policy is violated,
/// but it does not format prose, multi-line reports, or decide parse recovery.
/// Those responsibilities belong to higher diagnostic layers.
#[derive(Debug, Clone)]
pub struct LexError {
    /// Machine-readable class for recovery and diagnostics.
    pub kind: LexErrorKind,

    /// Half-open byte range in the original input, not the normalized identifier text.
    pub span: Span,

    /// Named catalog facts such as `issue`, offending text, or a replacement hint.
    ///
    /// May be empty; argument shape depends on the failure category and issue.
    pub args: Vec<DiagnosticArg>,

    /// Central-registry diagnostic identity attached by the lexer producer.
    pub diagnostic_id: Option<DiagnosticId>,
}

impl LexError {
    /// Construct a lexical error identified by a central-registry [`DiagnosticId`].
    #[must_use]
    pub fn from_id(id: DiagnosticId, kind: LexErrorKind, span: Span) -> Self {
        Self {
            kind,
            span,
            args: Vec::new(),
            diagnostic_id: Some(id),
        }
    }

    /// Append one named template argument and return the updated lexical error.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push(DiagnosticArg::new(name, value));
        self
    }
}

/// Non-fatal replacement advice for an undeclared, keyword-like identifier occurrence.
///
/// The identifier token is retained. This is a pack-provided hint, not proof
/// that changing the spelling makes the surrounding program valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocaleSuggestion {
    /// Reader pack id active when the suggestion occurred.
    pub pack_id: String,

    /// NFKC-normalized identifier spelling sent to the pack's suggestion hook.
    pub spelling: String,

    /// Pack-provided canonical replacement hint, not an automatic source rewrite.
    pub suggestion: String,

    /// Byte span of the misspelled source spelling in the original source.
    pub span: Span,
}

/// Non-fatal advisory for one identifier containing two or more visible Unicode scripts.
///
/// Classification observes NFKC-normalized text, ignoring Common, Inherited,
/// and Unknown scripts. Han, Hiragana and Katakana count as one Japanese
/// writing system, so a name drawn only from them is not mixed. It does not
/// detect every confusable or forbid mixed scripts: the scanner still emits a
/// normal identifier at the original span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixedScriptAdvisory {
    /// NFKC-normalized identifier text that triggered the advisory.
    pub spelling: String,

    /// Sorted distinct Unicode script names; scanner-created entries have at least two.
    ///
    /// Common, Inherited, and Unknown characters do not contribute script names.
    pub scripts: Vec<String>,

    /// Byte span of the identifier in the original source.
    pub span: Span,
}
