//! Stateful UTF-8 token scanning and per-result string storage.
//!
//! Accepts an already selected source body and an optional borrowed reader keyword pack.
//! Source loading, frontmatter, and locale-pack loading belong to the caller. The source
//! must fit in `u32` byte offsets; cursor operations preserve UTF-8 boundaries. Output is
//! one [`LexResult`] containing source-ordered tokens, their [`Interner`], lexical errors,
//! non-fatal locale/script advisories, and keyword/type identity and display-spelling maps.
//! Symbols are local to that interner; spans refer to the original body, never NFKC text.
//!
//! Identifier identity uses NFKC; literal payloads retain escapes without normalization,
//! and comment payloads omit the hash and trailing whitespace. Keyword words remain
//! identifiers, with identity tables supporting parser-owned claims. Numeric scanning
//! parses bounded magnitudes and floats while retaining text for large integers and
//! decimal precision. Delimiter-aware escape checks live in `textus_literal`; decoding,
//! ASCII/byte validation, template interpretation, and type selection happen elsewhere.
//!
//! Scanning accumulates structured errors and continues to EOF, sometimes emitting an
//! `Error` token and sometimes a partial literal. A terminal, empty-span EOF is always
//! emitted within the size bounds. A complete stream is not admission to parsing:
//! `radix_parser::parse_with_options` and the module driver stop on lexical errors.
//! This module mutates only owned in-memory state, returns diagnostics rather than
//! rendering them, and performs no file or process I/O. Token data lives in `token.rs`,
//! character traversal in `cursor.rs`, and keyword identities in `keywords.rs`.

use super::cursor::Cursor;
use super::keywords::{keyword_specs, keyword_token_kind};
use super::token::{Span, Symbol, Token, TokenKind};
use super::{LexError, LexErrorKind, LexResult, LocaleSuggestion, MixedScriptAdvisory};
use crate::KeywordPack;
use crate::string_literal::{
    GuillemetDecode, TextDelimiter, canonical_backtick_payload, canonical_guillemet_payload,
    first_invalid_escape,
};
use handroll::FxHashMap;
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;
use unicode_script::UnicodeScript;

/// Stable `issue` argument for a hash comment following code on the same line.
///
/// Used with `LexErrorKind::InlineComment`; the rejected tail becomes one error
/// token, and the following newline remains available to reset line state.
pub const INLINE_COMMENT_ISSUE: &str = "inline_hash_after_code";

/// Stable `issue` argument for a rejected lookalike glyph with a spelling hint.
///
/// Used with `LexErrorKind::CharacterUnexpected` and `char`/`suggestion` facts;
/// the hint does not normalize the glyph into an accepted operator.
pub const HOMOGLYPH_ISSUE: &str = "homoglyph_did_you_mean";

/// Owned string table giving lexer and later phases compact [`Symbol`] handles.
///
/// Handles are append-only indices local to this table, not global names or
/// persistent source identities. Cloning preserves existing handles; subsequent
/// insertions into the copies are independent. Keep tokens and syntax paired
/// with their originating table or an index-preserving reconstruction.
///
/// [`Interner::intern`] applies NFKC for identifier identity, including Unicode
/// compatibility forms. [`Interner::intern_raw`] preserves the supplied bytes for
/// literal and comment data. Both share one byte-exact deduplication map: an
/// identifier and a raw payload with identical stored text can share a handle.
/// Normalization here avoids repeating equivalence work in semantic lookup;
/// original authored spelling still requires the token span and source buffer.
///
/// The table is in-memory only. Callers must keep each newly allocated index
/// representable as `u32`; insertion does not check exhaustion of that namespace.
#[derive(Clone)]
pub struct Interner {
    // The reverse map deduplicates exact stored bytes; `strings` defines IDs.
    map: FxHashMap<String, Symbol>,
    strings: Vec<String>,
}

impl Interner {
    /// Create an empty table; the first distinct stored string receives index zero.
    ///
    /// Empty text is an ordinary internable value, not a missing-symbol sentinel.
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            strings: Vec::new(),
        }
    }

    /// Intern identifier text under NFKC and return its symbol handle.
    ///
    /// Use for identifiers and keyword-lookup keys only. The returned handle
    /// resolves to the normalized spelling, not necessarily the byte-exact
    /// spelling in source. Use token spans when diagnostics need the original
    /// bytes. For string, ascii, backtick, byte-literal, and comment payloads, call
    /// [`Interner::intern_raw`] instead.
    pub fn intern(&mut self, s: &str) -> Symbol {
        let normalized: String = s.nfkc().collect();
        self.intern_exact(normalized)
    }

    /// Intern text the caller has already NFKC-normalized.
    ///
    /// # Contract
    /// `s` must already be NFKC-normalized (for example by `scan_identifier`).
    /// Skipping a second NFKC pass removes a redundant allocation on the
    /// identifier hot path. Callers that hold unnormalized source must use
    /// [`Interner::intern`] instead.
    pub(crate) fn intern_normalized(&mut self, s: &str) -> Symbol {
        self.intern_exact(s.to_owned())
    }

    /// Intern payload text without Unicode normalization.
    ///
    /// Use for delimited literal contents and comment text so the supplied bytes
    /// are preserved in the resolved symbol. Reuses an existing handle on an exact
    /// byte match, including matches originally inserted by identifier interning.
    pub fn intern_raw(&mut self, s: &str) -> Symbol {
        self.intern_exact(s.to_owned())
    }

    /// Deduplicate a prepared spelling and append only genuinely new entries.
    ///
    /// Keeping vector order as identity makes reverse lookup and serialization
    /// independent of hash-map iteration order.
    fn intern_exact(&mut self, key: String) -> Symbol {
        if let Some(&sym) = self.map.get(&key) {
            return sym;
        }
        #[allow(clippy::cast_possible_truncation)]
        let sym = Symbol(self.strings.len() as u32);
        self.strings.push(key.clone());
        self.map.insert(key, sym);
        sym
    }

    /// Resolve a symbol back to its interned string content.
    ///
    /// Identifier symbols resolve to the NFKC form; literal and comment symbols
    /// resolve to the payload as stored. The borrow lasts no longer than `self`.
    ///
    /// # Panics
    ///
    /// Panics if the numeric index is out of bounds. A foreign table's in-range
    /// handle is not detected and can resolve to unrelated text; callers must
    /// supply a handle from this table or an index-preserving copy.
    #[must_use]
    pub fn resolve(&self, sym: Symbol) -> &str {
        &self.strings[sym.0 as usize]
    }

    /// Look up the symbol for a byte-exact interned string.
    ///
    /// Read-only reverse lookup over the intern table: no normalization, no
    /// insertion. Returns `None` if these exact bytes are absent, even when an
    /// NFKC-equivalent identifier was interned under different stored bytes.
    #[must_use]
    pub fn lookup(&self, s: &str) -> Option<Symbol> {
        self.map.get(s).copied()
    }

    /// Borrow all stored strings in symbol-index order, empty for a fresh table.
    ///
    /// Each position is the corresponding handle's numeric value. This view does
    /// not distinguish identifiers from raw payloads or reconstruct authored text.
    #[must_use]
    pub fn strings(&self) -> &[String] {
        &self.strings
    }

    /// Copy the stored strings in symbol-index order for transport or persistence.
    ///
    /// The vector, including an empty vector for a fresh table, is the wire shape;
    /// the reverse map is not serialized. Entries are byte-distinct, with NFKC
    /// already applied to identifier insertions but not to raw payloads. Rebuild
    /// with [`Interner::from_string_table`] without sorting or normalizing entries
    /// to retain handle identity. This method itself performs no serialization I/O.
    #[must_use]
    pub fn to_string_table(&self) -> Vec<String> {
        self.strings.clone()
    }

    /// Rebuild a table by raw-interning entries in the supplied order.
    ///
    /// For index-preserving reconstruction, supply byte-distinct entries in the
    /// original symbol order, as produced by [`Interner::to_string_table`]. Empty
    /// input constructs an empty table. No normalization or validity check is
    /// performed: duplicates are silently deduplicated, compacting later indices.
    /// Callers loading external tables must establish uniqueness before relying
    /// on serialized handles. Entries retain any already normalized identifiers
    /// and byte-exact literal/comment payloads.
    #[must_use]
    pub fn from_strings(strings: Vec<String>) -> Self {
        let mut interner = Self::new();
        for string in strings {
            interner.intern_raw(&string);
        }
        interner
    }

    /// Rebuild an interner from the serialized string table.
    ///
    /// Alias for [`Self::from_strings`] used by the HIR artifact loader. The same
    /// uniqueness and ordering preconditions apply when preserving symbol indices;
    /// this does not independently validate an artifact or its handles.
    #[must_use]
    pub fn from_string_table(strings: Vec<String>) -> Self {
        Self::from_strings(strings)
    }
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// LEXER STATE
// =============================================================================

/// Open delimiter tracked incrementally for line-start `||` disambiguation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Delimiter {
    Paren,
    Bracket,
    Brace,
}

/// Single-use scanner borrowing one source body and, optionally, a reader pack.
///
/// Owns its token buffers, diagnostics, advisory/identity tables, and interner;
/// [`Lexer::lex`] transfers them together so handles remain interpretable. The
/// source body must contain at most `u32::MAX` UTF-8 bytes. No length check or
/// frontmatter removal is done here; direct callers must enforce that bound.
/// Construct a fresh scanner for each source body.
pub struct Lexer<'a> {
    cursor: Cursor<'a>,
    /// `None` selects direct Latin-registry lookup; `Some` supplies reader spellings.
    locale_pack: Option<&'a dyn KeywordPack>,
    /// Parser claim policy, derived from the pack ID rather than diagnostic locale.
    keyword_surface: crate::KeywordSurfaceMode,
    /// Explicit permission for canonical Latin type fallback, separate from keyword claims.
    has_latin_fallback: bool,
    interner: Interner,
    tokens: Vec<Token>,
    errors: Vec<LexError>,
    locale_suggestions: Vec<LocaleSuggestion>,
    mixed_script_advisories: Vec<MixedScriptAdvisory>,
    advisories: Vec<crate::LexAdvisory>,
    /// Encountered normalized spelling to Latin keyword identity; not a token-index map.
    reader_keyword_latin_keys: HashMap<String, String>,
    /// Pack-wide reverse keyword spellings used by downstream diagnostics.
    reader_keyword_surfaces: HashMap<String, String>,
    /// Encountered normalized spelling to pack-declared type identity.
    reader_type_latin_keys: HashMap<String, String>,
    /// Pack-wide reverse type spellings, even for types absent from the source.
    reader_type_surfaces: HashMap<String, String>,
    /// Encountered deprecated keyword spellings for parser-side claim diagnostics.
    reader_deprecated_keywords: HashMap<String, crate::DeprecatedSpellingEntry>,
    /// Encountered deprecated type spellings for parser-side claim diagnostics.
    reader_deprecated_types: HashMap<String, crate::DeprecatedSpellingEntry>,
    /// Reader spelling to canonical key of each math prefix word.
    reader_math_prefix_keys: HashMap<String, &'static str>,
    /// Authored spellings for radix-prefixed or underscore-separated `Integer`
    /// tokens, and every `BigInteger` token, by `(start, end)`.
    authored_int_spellings: HashMap<(u32, u32), Symbol>,
    /// Active Faber language edition for edition-gated lexical rules.
    edition: radix_diagnostics::Edition,
    /// Code has been emitted since the last separately scanned line break.
    /// Literal-internal newlines are not trivia and do not reset this flag.
    line_has_code: bool,
    /// Open delimiter stack updated incrementally as tokens are emitted.
    delimiters: Vec<Delimiter>,
    /// Delimiter depth of the active `si`/`sin` condition head until `{`, `}`, `;`, `ergo`, or `secus` at that depth.
    condition_head_depth: Option<usize>,
    /// Whether the most recently emitted non-trivia token can end an expression.
    last_non_trivia_ends_expr: bool,
}

impl<'a> Lexer<'a> {
    /// Borrow a source body and initialize empty scanner-owned output buffers.
    ///
    /// Uses the direct Latin keyword registry until [`Lexer::with_locale_pack`]
    /// is called. The source must fit in `u32` bytes; construction does not check
    /// its length or scan any tokens. Empty source is valid and lexes to EOF only.
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        Self {
            cursor: Cursor::new(source),
            locale_pack: None,
            keyword_surface: crate::KeywordSurfaceMode::RegistryDirect,
            has_latin_fallback: false,
            interner: Interner::new(),
            tokens: Vec::new(),
            errors: Vec::new(),
            locale_suggestions: Vec::new(),
            mixed_script_advisories: Vec::new(),
            advisories: Vec::new(),
            reader_keyword_latin_keys: HashMap::new(),
            reader_keyword_surfaces: HashMap::new(),
            reader_type_latin_keys: HashMap::new(),
            reader_type_surfaces: HashMap::new(),
            reader_deprecated_keywords: HashMap::new(),
            reader_deprecated_types: HashMap::new(),
            reader_math_prefix_keys: crate::MATH_PREFIX_KEYS
                .iter()
                .map(|key| ((*key).to_owned(), *key))
                .collect(),
            authored_int_spellings: HashMap::new(),
            edition: radix_diagnostics::Edition::DEFAULT,
            line_has_code: false,
            delimiters: Vec::new(),
            condition_head_depth: None,
            last_non_trivia_ends_expr: false,
        }
    }

    /// Select the Faber language edition for this lexer run.
    #[must_use]
    pub fn with_edition(mut self, edition: radix_diagnostics::Edition) -> Self {
        self.edition = edition;
        self
    }

    /// Return the configured Faber language edition for this lexer run.
    #[must_use]
    pub const fn edition(&self) -> radix_diagnostics::Edition {
        self.edition
    }

    /// Configure reader spellings and parser claim policy before scanning.
    ///
    /// Borrows `pack` for the scanner lifetime and snapshots its reverse keyword
    /// and type surfaces for diagnostics. The pack ID selects registry-direct or
    /// pack-authoritative claiming; explicit Latin type fallback is recorded
    /// separately. This neither loads a pack nor changes diagnostic locale.
    /// Configure once per scanner: repeated calls replace the active pack but
    /// merge reverse maps without clearing spellings omitted by the later pack.
    #[must_use]
    pub fn with_locale_pack(mut self, pack: &'a dyn KeywordPack) -> Self {
        self.locale_pack = Some(pack);
        self.keyword_surface = crate::KeywordSurfaceMode::from_pack_id(Some(pack.pack_id()));
        self.has_latin_fallback = pack.has_latin_fallback();
        for spec in keyword_specs() {
            if let Some(spelling) = pack.keyword_spelling(spec.text) {
                self.reader_keyword_surfaces
                    .insert(spec.text.to_owned(), spelling.to_owned());
            }
        }
        for (latin_key, surface) in pack.type_surfaces() {
            self.reader_type_surfaces.insert(latin_key, surface);
        }
        // A pack replaces the registry-direct Latin words: only its own
        // method spellings read as prefix words.
        self.reader_math_prefix_keys.clear();
        for key in crate::MATH_PREFIX_KEYS {
            let spelling = pack.intrinsic_spelling(key).unwrap_or(key);
            self.reader_math_prefix_keys
                .insert(spelling.to_owned(), key);
        }
        self
    }

    /// Consume the source and return all lexer products together.
    ///
    /// Within the documented size bounds, emits source-ordered tokens including
    /// trivia and one final empty-span EOF, even after lexical errors. Empty
    /// input produces only EOF and an empty interner. Partial literals can remain
    /// literal tokens alongside errors, so inspecting token kinds is not enough
    /// to establish lexical success. Check `LexResult::errors` (or `success`)
    /// before parsing; the normal parser and driver refuse lexical failures.
    /// Advisories and locale suggestions alone are non-fatal.
    ///
    /// # Panics
    ///
    /// A source exceeding `u32::MAX` bytes violates the cursor representation
    /// bound and can panic during arithmetic or slicing, not produce a lexical
    /// diagnostic. The caller must enforce this bound before scanning.
    #[must_use]
    pub fn lex(mut self) -> LexResult {
        while !self.cursor.is_eof() {
            self.scan_token();
        }
        self.emit_token(TokenKind::Eof, self.cursor.pos());
        LexResult {
            source: self.cursor.slice(0, self.cursor.pos()).to_owned(),
            tokens: self.tokens,
            errors: self.errors,
            locale_suggestions: self.locale_suggestions,
            mixed_script_advisories: self.mixed_script_advisories,
            advisories: self.advisories,
            reader_keyword_latin_keys: self.reader_keyword_latin_keys,
            reader_keyword_surfaces: self.reader_keyword_surfaces,
            reader_type_latin_keys: self.reader_type_latin_keys,
            reader_type_surfaces: self.reader_type_surfaces,
            reader_deprecated_keywords: self.reader_deprecated_keywords,
            reader_deprecated_types: self.reader_deprecated_types,
            reader_math_prefix_keys: self.reader_math_prefix_keys,
            has_latin_fallback: self.has_latin_fallback,
            reader_pack_id: self.locale_pack.map(|pack| pack.pack_id().to_owned()),
            keyword_surface: self.keyword_surface,
            authored_int_spellings: self.authored_int_spellings,
            interner: self.interner,
        }
    }

    /// Attach the consumed byte range and update the hash-comment admission state.
    /// `start` must be a boundary in this cursor's source, no later than its position.
    fn emit_token(&mut self, kind: TokenKind, start: u32) {
        if Self::token_counts_as_line_code(&kind) {
            self.line_has_code = true;
        }
        match &kind {
            TokenKind::LParen => self.delimiters.push(Delimiter::Paren),
            TokenKind::LBracket => self.delimiters.push(Delimiter::Bracket),
            TokenKind::LBrace => {
                if self.condition_head_depth == Some(self.delimiters.len()) {
                    self.condition_head_depth = None;
                }
                self.delimiters.push(Delimiter::Brace);
            }
            TokenKind::RParen | TokenKind::RBracket => {
                self.delimiters.pop();
                if self
                    .condition_head_depth
                    .is_some_and(|depth| self.delimiters.len() < depth)
                {
                    self.condition_head_depth = None;
                }
            }
            TokenKind::RBrace => {
                self.delimiters.pop();
                if self
                    .condition_head_depth
                    .is_some_and(|depth| self.delimiters.len() <= depth)
                {
                    self.condition_head_depth = None;
                }
            }
            TokenKind::Semicolon => {
                if self.condition_head_depth == Some(self.delimiters.len()) {
                    self.condition_head_depth = None;
                }
            }
            TokenKind::Ident(symbol) => {
                let word = self.interner.resolve(*symbol);
                let latin_key = self.reader_keyword_latin_keys.get(word).map(String::as_str);
                if matches!(latin_key, Some("ergo" | "secus"))
                    || (self.locale_pack.is_none() && matches!(word, "ergo" | "secus"))
                {
                    if self.condition_head_depth == Some(self.delimiters.len()) {
                        self.condition_head_depth = None;
                    }
                } else if matches!(latin_key, Some("si" | "sin"))
                    || (self.locale_pack.is_none() && matches!(word, "si" | "sin"))
                {
                    self.condition_head_depth = Some(self.delimiters.len());
                }
            }
            _ => {}
        }
        if !kind.is_trivia() {
            self.last_non_trivia_ends_expr = self.token_ends_expression(&kind);
        }
        self.tokens
            .push(Token::new(kind, Span::new(start, self.cursor.pos())));
    }

    /// Only explicit newline and hash-comment trivia leave line-start admission open.
    /// Error tokens count as code so recovery cannot admit a second inline comment.
    fn token_counts_as_line_code(kind: &TokenKind) -> bool {
        *kind != TokenKind::Newline
            && !matches!(
                kind,
                TokenKind::LineComment(_) | TokenKind::InlineLineComment(_)
            )
    }

    /// Record a central-registry lexical error over the consumed range with optional extra facts.
    fn emit_error_with_args(
        &mut self,
        id: DiagnosticId,
        kind: LexErrorKind,
        start: u32,
        extra_args: Vec<DiagnosticArg>,
    ) {
        let mut err = LexError::from_id(id, kind, Span::new(start, self.cursor.pos()));
        err.args.extend(extra_args);
        self.errors.push(err);
    }

    /// Record a central-registry lexical error when no additional diagnostic arguments are needed.
    fn emit_id_error(&mut self, id: DiagnosticId, kind: LexErrorKind, start: u32) {
        self.errors.push(LexError::from_id(
            id,
            kind,
            Span::new(start, self.cursor.pos()),
        ));
    }

    /// Classify an already consumed operator scalar, extending only `!`/`?` joints.
    /// `None` leaves lookahead untouched so rejected-glyph diagnostics can run next.
    fn scan_operator(&mut self, c: char) -> Option<TokenKind> {
        let kind = match c {
            '.' => TokenKind::Dot,
            '‥' => TokenKind::DotDot,
            '…' => TokenKind::Ellipsis,
            '∧' => TokenKind::BitwiseAnd,
            '∨' => TokenKind::BitwiseOr,
            '⊻' => TokenKind::BitwiseXor,
            '∼' => TokenKind::BitwiseNot,
            '¬' => TokenKind::LogicalNot,
            '⇐' => TokenKind::BitwiseShl,
            '⇒' => TokenKind::BitwiseShr,
            '⇇' => TokenKind::Transfer,
            '⇜' => TokenKind::SinkInto,
            '↦' => TokenKind::Conversio,
            '↤' => TokenKind::ConversioAssign,
            '↠' => TokenKind::ConversioShaped,
            '↞' => TokenKind::ConversioShapedAssign,
            '↢' => TokenKind::AwaitAssign,
            '↑' => TokenKind::PostInc,
            // Rounding delimiters: `⌊x⌋` floor, `⌈x⌉` ceiling, `⌊x⌉` nearest.
            '⌊' => TokenKind::FloorOpen,
            '⌋' => TokenKind::FloorClose,
            '⌈' => TokenKind::CeilOpen,
            '⌉' => TokenKind::CeilClose,
            '↓' => TokenKind::PostDec,
            '▲' => TokenKind::TriangleUpFilled,
            '▼' => TokenKind::TriangleDownFilled,
            '△' => TokenKind::TriangleUpHollow,
            '▽' => TokenKind::TriangleDownHollow,
            '∷' => TokenKind::Verte,

            // Glyph products (tensor-glyphs family); single-codepoint scans.
            '⋅' => TokenKind::MiddleDot,
            '×' => TokenKind::Cross,
            '⊗' => TokenKind::CircledTimes,
            '⊙' => TokenKind::CircledDot,
            '⊘' => TokenKind::CircledDivide,
            '÷' => TokenKind::Obelus,
            // Prefix radicals (radical-glyphs family); single-codepoint scans.
            '√' => TokenKind::RadicalSqrt,
            '∛' => TokenKind::RadicalCbrt,
            '∜' => TokenKind::RadicalFourth,

            // Infix extrema (minmax-infix-glyphs family).
            '⊔' => TokenKind::Maximum,
            '⊓' => TokenKind::Minimum,

            '∞' => TokenKind::Infinity,

            // Postfix gradient selection (tensor-glyphs family).
            '∇' => TokenKind::Nabla,

            // Reduction glyph heads (Mathematical Operators block).
            '∑' => TokenKind::Sigma,
            '∏' => TokenKind::Pi,
            '∀' => TokenKind::ForAll,
            '∃' => TokenKind::Exists,

            '∴' => TokenKind::Therefore,
            '∪' => TokenKind::Cup,
            '∩' => TokenKind::Cap,
            '∖' => TokenKind::SetMinus,
            // Membership `x ∈ xs` / `x ∉ xs`, reverse membership `xs ∋ x` / `xs ∌ x`,
            // and inclusion `a ⊂ b` / `a ⊆ b` / `a ⊃ b` / `a ⊇ b`.
            // One spelling in every locale, no ASCII alias.
            '∈' => TokenKind::ElementOf,
            '∉' => TokenKind::NotElementOf,
            '∋' => TokenKind::ContainsMember,
            '∌' => TokenKind::NotContainsMember,
            '⊂' => TokenKind::Subset,
            '⊆' => TokenKind::SubsetEq,
            '⊃' => TokenKind::Supset,
            '⊇' => TokenKind::SupsetEq,
            '+' => TokenKind::Plus,
            '*' => TokenKind::Star,
            '%' => TokenKind::Percent,
            '-' => TokenKind::Minus,
            '=' => TokenKind::Eq,
            '!' => {
                if self.cursor.eat('[') {
                    TokenKind::BangBracket
                } else if self.cursor.eat('(') {
                    TokenKind::BangParen
                } else {
                    TokenKind::Bang
                }
            }
            '<' => TokenKind::LtAscii,
            '>' => TokenKind::GtAscii,
            '≺' => TokenKind::Lt,
            '≻' => TokenKind::Gt,
            '←' => TokenKind::Assign,
            '≡' => TokenKind::EqEq,
            '≢' => TokenKind::BangEq,
            '⊨' => TokenKind::Satisfies,
            '⊭' => TokenKind::NotSatisfies,
            '≅' => TokenKind::ApproxEq,
            '≇' => TokenKind::ApproxNotEq,
            '≈' => TokenKind::FuzzyEq,
            '≉' => TokenKind::FuzzyNotEq,
            '≼' => TokenKind::LtEq,
            '≽' => TokenKind::GtEq,
            // Whole-shape lattice comparison glyphs (`U+228F..U+2292`).
            '⊏' => TokenKind::SquareBelow,
            '⊑' => TokenKind::SquareBelowEq,
            '⊐' => TokenKind::SquareAbove,
            '⊒' => TokenKind::SquareAboveEq,
            '→' => TokenKind::Arrow,
            '↔' => TokenKind::RelationArrow,
            '⇥' => TokenKind::ExitArrow,
            // Default channel: `↦ T ⊥ value`. Same glyph in every locale.
            '⊥' => TokenKind::UpTack,
            // Value conditional `c ✓ a ✗ b`. Same glyphs in every locale.
            '✓' => TokenKind::Check,
            '✗' => TokenKind::Ballot,
            // Expression-position optional coalescing `⁇` (U+2047). Same glyph
            // in every locale; the word `vel` shares the tier.
            '⁇' => TokenKind::Coalesce,
            // Format operator `value ¶ "spec"`. Same glyph in every locale.
            '¶' => TokenKind::Pilcrow,
            '?' => {
                if self.cursor.eat('[') {
                    TokenKind::QuestionBracket
                } else if self.cursor.eat('(') {
                    TokenKind::QuestionParen
                } else {
                    TokenKind::Question
                }
            }
            _ => return None,
        };

        Some(kind)
    }

    /// Reopen hash-comment admission before emitting non-code newline trivia.
    fn emit_line_break(&mut self, start: u32) {
        self.line_has_code = false;
        self.emit_token(TokenKind::Newline, start);
    }

    /// Recognize LF, CR, or CRLF outside literals; CRLF shares one source span.
    /// Return `false` for other consumed characters without changing line state.
    fn scan_line_break(&mut self, start: u32, c: char) -> bool {
        match c {
            '\n' => {
                self.emit_line_break(start);
                true
            }
            '\r' => {
                if self.cursor.peek() == Some('\n') {
                    self.cursor.advance();
                }
                self.emit_line_break(start);
                true
            }
            _ => false,
        }
    }

    /// Remove separators before numeric parsing; separator placement is not validated.
    fn clean_numeric_text(text: &str) -> String {
        text.chars().filter(|&c| c != '_').collect()
    }

    /// Return `true` when `text` contains at least one non-zero digit in the
    /// significand (the part before any `e`/`E` exponent separator). Used to
    /// distinguish true zero (`0e-400`) from underflow (`1e-400`).
    fn has_non_zero_significand(text: &str) -> bool {
        for c in text.chars() {
            match c {
                '1'..='9' => return true,
                'e' | 'E' => break,
                _ => {}
            }
        }
        false
    }

    /// Scan after a consumed two-byte radix prefix using its valid-digit predicate.
    /// Empty digits or an adjacent invalid ASCII alphanumeric tail produce one
    /// error token; a valid magnitude beyond `u64` retains text instead of failing.
    fn scan_radix_int<P>(&mut self, start: u32, radix: u32, predicate: P, id: DiagnosticId)
    where
        P: Fn(char) -> bool,
    {
        self.cursor.eat_while(|c| predicate(c) || c == '_');

        // Trailing digits (or letters that look numeric-adjacent) that fail
        // the radix predicate must not leak as separate tokens. Consume them
        // and emit an error instead.
        if self
            .cursor
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() && !predicate(c))
        {
            self.cursor
                .eat_while(|c| c.is_ascii_alphanumeric() || c == '_');
            self.emit_id_error(id, LexErrorKind::NumberInvalid, start);
            self.emit_token(TokenKind::Error, start);
            return;
        }

        let end = self.cursor.pos();
        let raw_text = self.cursor.slice(start, end);
        let text = self.cursor.slice(start + 2, end);
        let clean = Self::clean_numeric_text(text);

        if let Ok(n) = u64::from_str_radix(&clean, radix) {
            let sym = self.interner.intern_raw(raw_text);
            self.authored_int_spellings.insert((start, end), sym);
            self.emit_token(TokenKind::Integer(n), start);
        } else if !clean.is_empty() {
            // A digit string beyond `u64` is still a valid big-integer literal:
            // the radix predicate already validated its digits. Keep the
            // authored spelling (prefix case and `_` separators) so format
            // presentation can re-emit it; value consumers re-parse via
            // `parse_big_literal`.
            self.emit_big_integer(raw_text, start);
        } else {
            self.emit_id_error(id, LexErrorKind::NumberInvalid, start);
            self.emit_token(TokenKind::Error, start);
        }
    }

    /// Emit an integer literal too large for `u64` as [`TokenKind::BigInteger`]
    /// carrying its authored digit text (decimal, or `0x`/`0o`/`0b` prefixed),
    /// and record that spelling for presentation.
    fn emit_big_integer(&mut self, text: &str, start: u32) {
        let end = self.cursor.pos();
        let text = self.interner.intern_raw(text);
        self.authored_int_spellings.insert((start, end), text);
        self.emit_token(TokenKind::BigInteger(text), start);
    }

    /// Emit a structured Trojan Source bidirectional control-character error at the exact control span.
    fn emit_bidi_control_error(&mut self, c: char, start: u32, end: u32) {
        self.errors.push(
            LexError::from_id(
                DiagnosticId::BidiControlCharacter,
                LexErrorKind::CharacterUnexpected,
                Span::new(start, end),
            )
            .with_arg("char", format!("U+{:04X}", c as u32)),
        );
    }

    /// Scan an already consumed source byte range for disallowed bidirectional override/isolate controls.
    ///
    /// Emits one [`DiagnosticId::BidiControlCharacter`] error per control at its exact byte span
    /// so comments and string/byte/regex literals cannot smuggle invisible directional reordering.
    fn check_bidi_controls_in_range(&mut self, range_start: u32, range_end: u32) {
        let mut found: Vec<(char, u32, u32)> = Vec::new();
        for (offset, ch) in self.cursor.slice(range_start, range_end).char_indices() {
            if is_trojan_bidi_control(ch) {
                #[allow(clippy::cast_possible_truncation)]
                let ch_start = range_start + offset as u32;
                #[allow(clippy::cast_possible_truncation)]
                let ch_end = ch_start + ch.len_utf8() as u32;
                found.push((ch, ch_start, ch_end));
            }
        }
        for (ch, ch_start, ch_end) in found {
            self.emit_bidi_control_error(ch, ch_start, ch_end);
        }
    }

    /// Intern raw contents after a closing delimiter or a recovery boundary.
    ///
    /// `start` points to the opener; lengths are delimiter byte lengths, not scalar
    /// counts. The opener and, when `terminated`, the closer must already have
    /// been consumed. Only a consumed closer is stripped, so unterminated tokens
    /// retain the entire available tail. All slice endpoints must be UTF-8 boundaries.
    fn finish_delimited_literal(
        &mut self,
        start: u32,
        open_len: u32,
        close_len: u32,
        terminated: bool,
    ) -> Symbol {
        let suffix_len = if terminated { close_len } else { 0 };
        let content_start = start + open_len;
        let content_end = self.cursor.pos().saturating_sub(suffix_len);
        self.check_bidi_controls_in_range(content_start, content_end);
        let text = self.cursor.slice(content_start, content_end);
        // Normalizing program data here would change its value before decoding.
        self.interner.intern_raw(text)
    }

    /// Emit one `LEX003 unknown_escape` diagnostic for the first escape in the
    /// literal's payload the delimiter does not allow.
    ///
    /// Only terminated literals are checked: recovery text has no reliable
    /// payload boundary, and the unterminated literal already has its own
    /// diagnostic. The diagnostic covers the whole consumed literal rather than
    /// the payload-relative offending offset. The token is still emitted either way.
    fn check_literal_escapes(
        &mut self,
        start: u32,
        sym: Symbol,
        delimiter: TextDelimiter,
        terminated: bool,
    ) {
        if !terminated {
            return;
        }
        let Some((_, escape)) = first_invalid_escape(self.interner.resolve(sym), delimiter) else {
            return;
        };
        self.emit_error_with_args(
            DiagnosticId::UnknownEscape,
            LexErrorKind::EscapeInvalid,
            start,
            vec![DiagnosticArg::new("escape", escape.to_string())],
        );
    }

    /// Keep escaped delimiters out of the closing-delimiter search.
    /// Consumes a backslash plus one scalar if present; EOF after `\` is harmless.
    fn skip_escaped_char(&mut self) {
        self.cursor.advance();
        self.cursor.advance();
    }

    /// Skip one escape inside a single-line literal.
    ///
    /// A backslash before a newline must not turn a single-line literal into
    /// a multiline one. Advance past just the backslash so the next loop iteration
    /// hits the newline rejection branch.
    fn skip_single_line_escape(&mut self) {
        if matches!(self.cursor.peek_next(), Some('\n' | '\r')) {
            self.cursor.advance();
        } else {
            self.skip_escaped_char();
        }
    }

    /// Scan one token or recoverable lexical error from the current position.
    ///
    /// This is the scanner's dispatch boundary. Specialized scanners own
    /// token-family policy, while this method owns mode reset, whitespace, and
    /// fallback behavior for characters with no token meaning.
    fn scan_token(&mut self) {
        let start = self.cursor.pos();

        let Some(c) = self.cursor.advance() else {
            return;
        };

        if self.scan_line_break(start, c) {
            return;
        }

        if matches!(c, ' ' | '\t') {
            return;
        }

        if is_trojan_bidi_control(c) {
            self.emit_bidi_control_error(c, start, self.cursor.pos());
            self.emit_token(TokenKind::Error, start);
            return;
        }

        if let Some(spec) = crate::lookup_deprecated_glyph(c) {
            let span = Span::new(start, self.cursor.pos());
            match crate::classify_deprecated_glyph(spec, self.edition, span) {
                crate::GlyphLexAction::Canonical { kind, advisory } => {
                    self.advisories.push(advisory);
                    self.emit_token(kind, start);
                    return;
                }
                crate::GlyphLexAction::Retired { kind } => {
                    self.emit_token(kind, start);
                    return;
                }
                crate::GlyphLexAction::Purged => {
                    // Tombstone expired: fall through to ordinary unknown-character lex error.
                }
            }
        }

        let kind = match c {
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            '{' => TokenKind::LBrace,
            '}' => TokenKind::RBrace,
            '[' => TokenKind::LBracket,
            ']' => TokenKind::RBracket,
            ',' => TokenKind::Comma,
            ':' => TokenKind::Colon,
            ';' => TokenKind::Semicolon,
            '@' => TokenKind::At,
            '#' => return self.scan_hash_comment(start),
            '"' => return self.scan_string(start),
            '\'' => return self.scan_ascii_string(start),
            '`' => return self.scan_backtick_string(start),
            '|' => {
                if self.cursor.peek() == Some('|') && self.pipe_follows_expression() {
                    self.cursor.advance();
                    let span = Span::new(start, self.cursor.pos());
                    let word = self
                        .reader_keyword_surfaces
                        .get("aut")
                        .cloned()
                        .unwrap_or_else(|| "aut".to_owned());
                    self.emit_error_with_args(
                        DiagnosticId::UnexpectedCharacter,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![
                            DiagnosticArg::new("char", "||"),
                            DiagnosticArg::new("keyword", "aut"),
                        ],
                    );
                    let kind = self.keyword_or_ident(&word, span);
                    return self.emit_token(kind, start);
                }
                return self.scan_byte_string(start);
            }
            '«' => return self.scan_guillemet_block_string(start),
            '/' => return self.scan_slash(start),
            '0'..='9' => return self.scan_number(start, c),
            // Modifier letters normalize into identifiers; intercept before NFKC.
            '⊺' => return self.emit_token(TokenKind::Transpose, start),
            'ⅈ' => return self.emit_token(TokenKind::Imaginary, start),
            '⁻' | '⁰' | '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹' => {
                return self.scan_superscript_int(start, c);
            }
            'ᵗ' | '⊤' => {
                self.emit_error_with_args(
                    DiagnosticId::HomoglyphDidYouMean,
                    LexErrorKind::CharacterUnexpected,
                    start,
                    vec![
                        DiagnosticArg::new("char", c.to_string()),
                        DiagnosticArg::new("suggestion", "⊺"),
                    ],
                );
                TokenKind::Error
            }

            // Pi is a literal atom, claimed before identifier scanning.
            'π' => return self.emit_token(TokenKind::MathAtom(crate::MathAtom::Pi), start),
            c if is_ident_start(c) => return self.scan_identifier(start),
            c => {
                // `&&` is the mainstream logical AND. Report it once at the
                // operator, pointing at the locale's `et` word, and recover as
                // that word so the operand and body still parse.
                if c == '&' && self.cursor.peek() == Some('&') {
                    self.cursor.advance();
                    let span = Span::new(start, self.cursor.pos());
                    let word = self
                        .reader_keyword_surfaces
                        .get("et")
                        .cloned()
                        .unwrap_or_else(|| "et".to_owned());
                    self.emit_error_with_args(
                        DiagnosticId::UnexpectedCharacter,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![
                            DiagnosticArg::new("char", "&&"),
                            DiagnosticArg::new("keyword", "et"),
                        ],
                    );
                    let kind = self.keyword_or_ident(&word, span);
                    return self.emit_token(kind, start);
                }
                // ASCII `~` is the mainstream bitwise NOT. Report it once at
                // the operator, pointing at `∼` (U+223C), and recover as
                // `TokenKind::BitwiseNot` so downstream parsing stays clean.
                if c == '~' {
                    self.emit_error_with_args(
                        DiagnosticId::AsciiOperatorRetired,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![
                            DiagnosticArg::new("operator", "~"),
                            DiagnosticArg::new("glyph", "∼"),
                        ],
                    );
                    return self.emit_token(TokenKind::BitwiseNot, start);
                }
                // ASCII `??` is the mainstream coalesce. Report it once at
                // the operator, pointing at `⁇` (U+2047), and recover as
                // `TokenKind::Coalesce` so downstream parsing stays clean.
                if c == '?' && self.cursor.peek() == Some('?') {
                    self.cursor.advance();
                    self.emit_error_with_args(
                        DiagnosticId::AsciiOperatorRetired,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![
                            DiagnosticArg::new("operator", "??"),
                            DiagnosticArg::new("glyph", "⁇"),
                        ],
                    );
                    return self.emit_token(TokenKind::Coalesce, start);
                }
                if let Some(kind) = self.scan_operator(c) {
                    kind
                } else if let Some(suggestion) = homoglyph_suggestion(c) {
                    self.emit_error_with_args(
                        DiagnosticId::HomoglyphDidYouMean,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![
                            DiagnosticArg::new("char", c.to_string()),
                            DiagnosticArg::new("suggestion", suggestion),
                        ],
                    );
                    TokenKind::Error
                } else {
                    self.emit_error_with_args(
                        DiagnosticId::UnexpectedCharacter,
                        LexErrorKind::CharacterUnexpected,
                        start,
                        vec![DiagnosticArg::new("char", diagnostic_char(c))],
                    );
                    TokenKind::Error
                }
            }
        };

        self.emit_token(kind, start);
    }

    // =========================================================================
    // COMMENT SCANNERS
    // =========================================================================

    /// `#` opens a comment wherever it occurs outside a delimited literal. A
    /// comment after code is marked inline for the parser's boundary check.
    fn scan_hash_comment(&mut self, start: u32) {
        let inline = self.line_has_code;
        self.cursor.eat_while(|c| !matches!(c, '\n' | '\r'));
        let comment_end = self.cursor.pos();
        self.check_bidi_controls_in_range(start + 1, comment_end);

        let text = self.cursor.slice(start + 1, comment_end);
        // Preserve authored spelling, but omit trailing whitespace from trivia data;
        // the span still covers the entire comment for source-based presentation.
        let sym = self.interner.intern_raw(text.trim_end());

        let kind = if inline {
            TokenKind::InlineLineComment(sym)
        } else {
            TokenKind::LineComment(sym)
        };
        self.emit_token(kind, start);
    }

    /// Scan `/` as division, a regex body opener, or a rejected C-style comment.
    ///
    /// WHY: `//` and `/* */` are ubiquitous in other languages but are not Faber
    /// trivia. Emitting two `Slash` tokens leaves the parser reporting a useless
    /// "expected expression" at statement boundaries.
    ///
    /// When the previous emitted token is the regex type word or `_`, the slash
    /// opens a raw regex body instead of dividing. The empty-body check runs
    /// before the C-style comment branch so `regex //` reports
    /// `empty_regex_literal`, not a line comment.
    fn scan_slash(&mut self, start: u32) {
        if self.previous_token_is_regex_type_word() {
            self.scan_regex_body(start);
            return;
        }

        match self.cursor.peek() {
            Some('/') => {
                self.cursor.advance();
                self.cursor.eat_while(|c| !matches!(c, '\n' | '\r'));
                self.check_bidi_controls_in_range(start + 2, self.cursor.pos());
                self.emit_id_error(
                    DiagnosticId::CStyleLineComment,
                    LexErrorKind::CommentSyntaxInvalid,
                    start,
                );
                self.emit_token(TokenKind::Error, start);
            }
            Some('*') => {
                self.cursor.advance();
                let mut terminated = false;
                while let Some(c) = self.cursor.advance() {
                    if c == '*' && self.cursor.eat('/') {
                        terminated = true;
                        break;
                    }
                }
                self.check_bidi_controls_in_range(start + 2, self.cursor.pos());
                let id = if terminated {
                    DiagnosticId::CStyleBlockComment
                } else {
                    DiagnosticId::UnterminatedCStyleBlockComment
                };
                self.emit_id_error(id, LexErrorKind::CommentSyntaxInvalid, start);
                self.emit_token(TokenKind::Error, start);
            }
            _ => self.emit_token(TokenKind::Slash, start),
        }
    }

    /// Whether the token immediately before the current `/` opens a regex body.
    ///
    /// Only the immediately preceding emitted token qualifies; trivia is not
    /// skipped, so a newline or comment prevents this interpretation. The type word
    /// is resolved through the active pack: with a pack, its Latin identity must be
    /// `regex`; without one, the spelling itself must be `regex`. An identifier
    /// preceded by `.` is a member access, not the type word.
    fn previous_token_is_regex_type_word(&self) -> bool {
        let Some(previous) = self.tokens.last() else {
            return false;
        };
        let sym = match previous.kind {
            TokenKind::Underscore(_) => return true,
            TokenKind::Ident(sym) => sym,
            _ => return false,
        };

        if self.tokens.len() >= 2
            && matches!(self.tokens[self.tokens.len() - 2].kind, TokenKind::Dot)
        {
            return false;
        }

        let text = self.interner.resolve(sym);
        match self.locale_pack {
            Some(pack) => pack.type_latin_key(text) == Some("regex"),
            None => text == "regex",
        }
    }

    /// Scan a raw `/.../` regex body opened by the type word or `_`.
    ///
    /// The body runs to the next unescaped `/` on the same line. A backslash
    /// consumes the following character so `\/` does not terminate and stays
    /// in the payload as authored. Newline or EOF before the closing slash
    /// reports `unterminated_regex_literal`; an immediate closing slash reports
    /// `empty_regex_literal` and emits [`TokenKind::Error`]. A slash inside a
    /// character class still ends the body because the scanner does not parse
    /// classes, so `regex /[\/]/` is the escaped form and `regex /[/]/` stops
    /// the body at the bracket.
    fn scan_regex_body(&mut self, start: u32) {
        if self.cursor.peek() == Some('/') {
            self.cursor.advance();
            self.emit_id_error(
                DiagnosticId::EmptyRegexLiteral,
                LexErrorKind::UnterminatedString,
                start,
            );
            self.emit_token(TokenKind::Error, start);
            return;
        }

        let mut terminated = false;
        loop {
            match self.cursor.peek() {
                None | Some('\n' | '\r') => {
                    self.emit_id_error(
                        DiagnosticId::UnterminatedRegexLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\\') => self.skip_single_line_escape(),
                Some('/') => {
                    self.cursor.advance();
                    terminated = true;
                    break;
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        let sym = self.finish_delimited_literal(start, 1, 1, terminated);
        self.emit_token(TokenKind::RegexString(sym), start);
    }

    // =========================================================================
    // STRING SCANNERS
    // =========================================================================

    /// Preserve a single-quoted ASCII payload, recovering before newline or at EOF.
    /// Even an unterminated payload becomes `AsciiString` alongside its error.
    /// Escape vocabulary and ASCII range checks belong to `ascii_literal`, not here.
    fn scan_ascii_string(&mut self, start: u32) {
        let mut terminated = false;
        loop {
            match self.cursor.peek() {
                None => {
                    self.emit_id_error(
                        DiagnosticId::UnterminatedAsciiLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\n' | '\r') => {
                    self.emit_id_error(
                        DiagnosticId::NewlineInAsciiLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\\') => self.skip_single_line_escape(),
                Some('\'') => {
                    self.cursor.advance();
                    terminated = true;
                    break;
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        let sym = self.finish_delimited_literal(start, 1, 1, terminated);
        self.emit_token(TokenKind::AsciiString(sym), start);
    }

    /// Scan a captured `forma` template literal delimited by backticks.
    ///
    /// Backtick templates may span multiple lines. Escape handling follows the
    /// same shallow delimiter-search skip as `scan_string`. Terminated payloads
    /// also receive delimiter-aware escape validation; template placeholders are
    /// not interpreted here. EOF retains a partial token and an error.
    fn scan_backtick_string(&mut self, start: u32) {
        let mut terminated = false;
        loop {
            match self.cursor.peek() {
                None => {
                    self.emit_id_error(
                        DiagnosticId::UnterminatedBacktickTemplateLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\\') => self.skip_escaped_char(),
                Some('`') => {
                    self.cursor.advance();
                    terminated = true;
                    break;
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        let mut sym = self.finish_delimited_literal(start, 1, 1, terminated);
        // Validate escapes on the authored payload before glyph canonicalization.
        // Otherwise `\↵` becomes `\\\u{21B5}` and suppresses E0078.
        self.check_literal_escapes(start, sym, TextDelimiter::Backtick, terminated);
        if terminated {
            // `forma` does not expand `↵`; spell it `\u{21B5}` so the shared
            // decoder yields the literal glyph.
            let canonical = canonical_backtick_payload(self.interner.resolve(sym));
            sym = self.interner.intern_raw(&canonical);
        }
        self.emit_token(TokenKind::BacktickString(sym), start);
    }

    /// A doubled pipe is an operator only after an expression, not in an operand slot.
    fn pipe_follows_expression(&self) -> bool {
        if !self.line_has_code {
            let inside_expr_delim = matches!(
                self.delimiters.last(),
                Some(Delimiter::Paren | Delimiter::Bracket)
            );
            let in_condition_head = self.condition_head_depth == Some(self.delimiters.len());
            if !inside_expr_delim && !in_condition_head {
                return false;
            }
        }
        self.last_non_trivia_ends_expr
    }

    fn token_ends_expression(&self, kind: &TokenKind) -> bool {
        match kind {
            TokenKind::Ident(symbol) => {
                let word = self.interner.resolve(*symbol);
                match self.reader_keyword_latin_keys.get(word).map(String::as_str) {
                    None | Some("verum" | "falsum" | "nulla") => true,
                    _ => false,
                }
            }
            TokenKind::Integer(_)
            | TokenKind::BigInteger(_)
            | TokenKind::FloatText { .. }
            | TokenKind::Infinity
            | TokenKind::MathAtom(_)
            | TokenKind::String(_)
            | TokenKind::AsciiString(_)
            | TokenKind::BacktickString(_)
            | TokenKind::BytesString(_)
            | TokenKind::RegexString(_)
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::RBrace
            | TokenKind::Transpose
            | TokenKind::Imaginary
            | TokenKind::SuperscriptInt { .. } => true,
            _ => false,
        }
    }

    /// Scan a compile-time byte literal delimited by ASCII pipes.
    ///
    /// Captures any contents until `|`; the expected hex/whitespace vocabulary is
    /// not checked here. `||` is empty. Newlines are retained, and backslashes have
    /// no special role.
    /// EOF retains a partial token alongside an error. Hex-pair validation belongs
    /// to `octeti_literal`, used by semantic analysis, rather than to tokenization.
    fn scan_byte_string(&mut self, start: u32) {
        // A pipe immediately after a declaration's type occupies the union
        // operator slot, not an expression slot where a byte literal can start.
        if matches!(self.tokens.as_slice(), [.., Token { kind: TokenKind::Ident(head), .. }, Token { kind: TokenKind::Ident(_), .. }]
            if self.reader_keyword_latin_keys.get(self.interner.resolve(*head)).is_some_and(|key| matches!(key.as_str(), "sit" | "varia" | "fixum")))
        {
            self.emit_error_with_args(
                DiagnosticId::AsciiOperatorRetired,
                LexErrorKind::CharacterUnexpected,
                start,
                vec![
                    DiagnosticArg::new("operator", "|"),
                    DiagnosticArg::new("glyph", "∪"),
                ],
            );
            self.emit_token(TokenKind::Cup, start);
            return;
        }
        let mut terminated = false;
        loop {
            match self.cursor.peek() {
                None => {
                    self.emit_id_error(
                        DiagnosticId::UnterminatedBytesLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('|') => {
                    self.cursor.advance();
                    terminated = true;
                    break;
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        let sym = self.finish_delimited_literal(start, 1, 1, terminated);
        self.emit_token(TokenKind::BytesString(sym), start);
    }

    /// Scan a single-line string literal delimited by double quotes.
    ///
    /// Single-line strings recover at newline or EOF. Escape handling is
    /// shallow during delimiter search, then delimiter-aware validation checks a
    /// terminated payload without decoding it. A bad escape or missing terminator
    /// still emits `String` alongside the diagnostic, not an `Error` token.
    fn scan_string(&mut self, start: u32) {
        let mut terminated = false;
        loop {
            match self.cursor.peek() {
                None => {
                    self.emit_id_error(
                        DiagnosticId::UnterminatedStringLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\n' | '\r') => {
                    self.emit_id_error(
                        DiagnosticId::NewlineInStringLiteral,
                        LexErrorKind::UnterminatedString,
                        start,
                    );
                    break;
                }
                Some('\\') => self.skip_single_line_escape(),
                Some('"') => {
                    self.cursor.advance();
                    terminated = true;
                    break;
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        let sym = self.finish_delimited_literal(start, 1, 1, terminated);
        self.check_literal_escapes(start, sym, TextDelimiter::Quote, terminated);
        self.emit_token(TokenKind::String(sym), start);
    }

    /// Scan a backslash-raw block string literal delimited by guillemets `«` and `»`.
    ///
    /// Guillemets nest by balanced depth: `«` opens one more level and the
    /// literal closes on the `»` that returns to depth zero. A backslash is
    /// payload, never an escape, so `E0078` does not apply. An unterminated
    /// literal reports `E0067` at the unmatched inner `«` when one is open.
    /// The terminated payload is collapsed and dedented into the short-string
    /// escape vocabulary, so the emitted `String` symbol decodes like `"…"`.
    /// A leading-newline payload with an under-indented interior line reports
    /// `E1915` and keeps its verbatim text.
    fn scan_guillemet_block_string(&mut self, start: u32) {
        let mut terminated = false;
        let mut depth: u32 = 1;
        // Stack of inner `«` open positions (outer delimiter is `start`). A
        // single slot would overwrite on nested opens and, after a close at
        // depth ≥ 3, leave the closed open as the E0067 span.
        let mut inner_opens: Vec<u32> = Vec::new();

        loop {
            match self.cursor.peek() {
                None => {
                    self.errors.push(LexError::from_id(
                        DiagnosticId::UnterminatedGuillemetBlockStringLiteral,
                        LexErrorKind::UnterminatedString,
                        Span::new(
                            inner_opens.last().copied().unwrap_or(start),
                            self.cursor.pos(),
                        ),
                    ));
                    break;
                }
                Some('«') => {
                    inner_opens.push(self.cursor.pos());
                    depth += 1;
                    self.cursor.advance();
                }
                Some('»') => {
                    self.cursor.advance();
                    depth -= 1;
                    if depth == 0 {
                        terminated = true;
                        break;
                    }
                    inner_opens.pop();
                }
                _ => {
                    self.cursor.advance();
                }
            }
        }

        #[allow(clippy::cast_possible_truncation)]
        let open_len = '«'.len_utf8() as u32;
        #[allow(clippy::cast_possible_truncation)]
        let close_len = '»'.len_utf8() as u32;
        let mut sym = self.finish_delimited_literal(start, open_len, close_len, terminated);
        if terminated {
            match canonical_guillemet_payload(self.interner.resolve(sym)) {
                GuillemetDecode::Canonical(text) => sym = self.interner.intern_raw(&text),
                GuillemetDecode::UnderIndented { line } => {
                    self.emit_error_with_args(
                        DiagnosticId::GuillemetIndentMismatch,
                        LexErrorKind::EscapeInvalid,
                        start,
                        vec![DiagnosticArg::new("line", line.to_string())],
                    );
                }
            }
        }
        self.emit_token(TokenKind::String(sym), start);
    }

    // =========================================================================
    // NUMBER SCANNER
    // =========================================================================

    /// Scan a numeric literal and store its parsed value in the token.
    ///
    /// Faber accepts decimal integers/floats, exponent forms, radix-prefixed
    /// integers, and `_` separators, whose placement is not checked. Signs are
    /// separate operators except inside exponents. A `.` starts a float only when
    /// followed by a digit, preserving member access after integers. Large valid
    /// integers retain digit text; decimal floats retain text plus an `f64`.
    /// Malformed floats, infinity from decimal overflow, and nonzero significands
    /// rounded to zero produce diagnostics and `Error`; nonzero subnormals pass.
    fn scan_number(&mut self, start: u32, first: char) {
        if first == '0' {
            match self.cursor.peek() {
                Some('x' | 'X') => {
                    self.cursor.advance();
                    self.scan_radix_int(
                        start,
                        16,
                        |c| c.is_ascii_hexdigit(),
                        DiagnosticId::InvalidHexadecimalNumber,
                    );
                    return;
                }
                Some('b' | 'B') => {
                    self.cursor.advance();
                    self.scan_radix_int(
                        start,
                        2,
                        |c| c == '0' || c == '1',
                        DiagnosticId::InvalidBinaryNumber,
                    );
                    return;
                }
                Some('o' | 'O') => {
                    self.cursor.advance();
                    self.scan_radix_int(
                        start,
                        8,
                        |c| ('0'..='7').contains(&c),
                        DiagnosticId::InvalidOctalNumber,
                    );
                    return;
                }
                _ => {}
            }
        }

        self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');

        let is_float = if self.cursor.peek() == Some('.')
            && self.cursor.peek_next().is_some_and(|c| c.is_ascii_digit())
        {
            self.cursor.advance();
            self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');
            true
        } else {
            false
        };

        let has_exp = if self.cursor.peek() == Some('e') || self.cursor.peek() == Some('E') {
            self.cursor.advance();
            if !self.cursor.eat('+') {
                self.cursor.eat('-');
            }
            self.cursor.eat_while(|c| c.is_ascii_digit() || c == '_');
            true
        } else {
            false
        };

        let text = self.cursor.slice(start, self.cursor.pos());
        let clean = Self::clean_numeric_text(text);

        if is_float || has_exp {
            match clean.parse::<f64>() {
                Ok(n) if n.is_infinite() => {
                    self.emit_id_error(
                        DiagnosticId::FloatOverflow,
                        LexErrorKind::NumberInvalid,
                        start,
                    );
                    self.emit_token(TokenKind::Error, start);
                }
                Ok(n) if n == 0.0 && Self::has_non_zero_significand(&clean) => {
                    self.emit_id_error(
                        DiagnosticId::FloatUnderflow,
                        LexErrorKind::NumberInvalid,
                        start,
                    );
                    self.emit_token(TokenKind::Error, start);
                }
                Ok(n) => {
                    // Keep decimal spelling as well as its binary approximation:
                    // later decimal-width consumers must not reconstruct it from f64.
                    let text = self.interner.intern_raw(&clean);
                    self.emit_token(TokenKind::FloatText { value: n, text }, start);
                }
                Err(_) => {
                    self.emit_id_error(
                        DiagnosticId::InvalidFloatingPointNumber,
                        LexErrorKind::NumberInvalid,
                        start,
                    );
                    self.emit_token(TokenKind::Error, start);
                }
            }
        } else if let Ok(n) = clean.parse::<u64>() {
            if text.contains('_') {
                let end = self.cursor.pos();
                let sym = self.interner.intern_raw(text);
                self.authored_int_spellings.insert((start, end), sym);
            }
            self.emit_token(TokenKind::Integer(n), start);
        } else if !clean.is_empty() && clean.bytes().all(|b| b.is_ascii_digit()) {
            // Valid digits beyond `u64` must survive for later type-specific bounds.
            // Keep the authored `_`-separated spelling for presentation.
            self.emit_big_integer(text, start);
        } else {
            self.emit_id_error(
                DiagnosticId::InvalidInteger,
                LexErrorKind::NumberInvalid,
                start,
            );
            self.emit_token(TokenKind::Error, start);
        }
    }

    // =========================================================================
    // SUPERSCRIPT INTEGER EXPONENT SCANNER
    // =========================================================================

    /// Scan a contiguous superscript integer exponent (`⁻? [⁰¹²³⁴⁵⁶⁷⁸⁹]+`).
    ///
    /// Consumes the entire contiguous run of superscript digits and minus signs
    /// so malformed sequences (`⁻`, `⁻⁻²`, `²⁻³`) and values exceeding `u64::MAX`
    /// report exact full-token spans. ASCII caret (`^`) is never accepted here.
    fn scan_superscript_int(&mut self, start: u32, first: char) {
        let negative = first == '⁻';
        let mut value: u64 = 0;
        let mut saw_digit = false;
        let mut malformed = false;
        let mut overflow = false;

        if let Some(digit) = superscript_digit_value(first) {
            value = digit;
            saw_digit = true;
        }

        while let Some(c) = self.cursor.peek() {
            if let Some(digit) = superscript_digit_value(c) {
                self.cursor.advance();
                saw_digit = true;
                match value.checked_mul(10).and_then(|v| v.checked_add(digit)) {
                    Some(next) => value = next,
                    None => overflow = true,
                }
            } else if c == '⁻' {
                self.cursor.advance();
                malformed = true;
            } else {
                break;
            }
        }

        if malformed || !saw_digit {
            self.emit_id_error(
                DiagnosticId::InvalidSuperscriptExponent,
                LexErrorKind::NumberInvalid,
                start,
            );
            self.emit_token(TokenKind::Error, start);
        } else if overflow {
            self.emit_id_error(
                DiagnosticId::SuperscriptExponentOverflow,
                LexErrorKind::NumberInvalid,
                start,
            );
            self.emit_token(TokenKind::Error, start);
        } else {
            self.emit_token(TokenKind::SuperscriptInt { negative, value }, start);
        }
    }

    // =========================================================================
    // IDENTIFIER AND KEYWORD SCANNER
    // =========================================================================

    /// Scan a Unicode identifier and record keyword identity when applicable.
    ///
    /// Identifier boundaries use Unicode XID rules plus `_`. Registered
    /// keyword spellings still lex as identifiers; their latin keys are
    /// recorded for parser claim.
    fn scan_identifier(&mut self, start: u32) {
        // U+1D40 is XID-compatible under NFKC, but it is a postfix operator
        // rather than identifier text. Make it a lexical boundary so `xᵀ`
        // produces `Ident("x")`, `TransposeRetired` instead of one normalized name.
        // The lowercase lookalike must also split before NFKC erases it.
        self.cursor
            .eat_while(|c| !matches!(c, 'ᵀ' | 'ᵗ' | 'ⅈ') && is_ident_continue(c));

        let text = self.cursor.slice(start, self.cursor.pos());
        let normalized: String = text.nfkc().collect();
        let span = Span::new(start, self.cursor.pos());
        // Report suspicious script mixing without changing identifier acceptance.
        if let Some(scripts) = mixed_script_names(&normalized) {
            self.mixed_script_advisories.push(MixedScriptAdvisory {
                spelling: normalized.clone(),
                scripts,
                span,
            });
        }
        let kind = self.keyword_or_ident(&normalized, span);
        self.emit_token(kind, start);
    }

    /// Resolve keyword spellings under the active source surface, or intern identifier text.
    ///
    /// `text` is already NFKC-normalized by `scan_identifier`. Identifier paths
    /// use `intern_normalized` so NFKC runs once per token.
    ///
    /// Returns `Underscore` for `_`, otherwise `Ident`, never a keyword token.
    /// Without a pack, only registry rows with a token identity are recorded;
    /// parser registry lookup handles tokenless rows. With a pack, declared
    /// keyword and type identities are recorded independently, and undeclared
    /// names may receive a non-fatal spelling suggestion. Neither path rewrites
    /// the identifier payload into its Latin identity.
    fn keyword_or_ident(&mut self, text: &str, span: Span) -> TokenKind {
        if text == "_" {
            return TokenKind::Underscore(self.interner.intern_normalized(text));
        }

        let Some(pack) = self.locale_pack else {
            // Record token-bearing registry rows for uniform parser lookup.
            // Tokenless contextual rows stay absent here; the direct-registry
            // parser path can still claim them in their owning grammar slots.
            if keyword_token_kind(text).is_some() {
                self.reader_keyword_latin_keys
                    .insert(text.to_string(), text.to_string());
            }
            return TokenKind::Ident(self.interner.intern_normalized(text));
        };

        // Pack surface. Declared keyword/type spellings lex as identifiers
        // with their Latin key recorded; the parser claims them by identity.
        let mut declared = false;
        if let Some(latin_key) = pack.keyword_latin_key(text) {
            self.reader_keyword_latin_keys
                .insert(text.to_string(), latin_key.to_string());
            declared = true;
        } else if let Some(entry) = pack.deprecated_keyword_spelling(text) {
            self.reader_keyword_latin_keys
                .insert(text.to_string(), entry.key.clone());
            self.reader_deprecated_keywords
                .insert(text.to_string(), entry);
            declared = true;
        }

        if let Some(latin_key) = pack.type_latin_key(text) {
            self.reader_type_latin_keys
                .insert(text.to_string(), latin_key.to_string());
            declared = true;
        } else if let Some(entry) = pack.deprecated_type_spelling(text) {
            self.reader_type_latin_keys
                .insert(text.to_string(), entry.key.clone());
            self.reader_deprecated_types.insert(text.to_string(), entry);
            declared = true;
        }

        // An exact declared keyword/type spelling lexes as an identifier and is
        // claimed by the parser (keywords in grammar slots) or canonicalized
        // through `reader_type_latin_keys` (types), so it must not receive a
        // variant-spelling suggestion.
        if declared {
            return TokenKind::Ident(self.interner.intern_normalized(text));
        }

        if let Some(suggestion) = pack.keyword_suggestion(text) {
            self.locale_suggestions.push(LocaleSuggestion {
                pack_id: pack.pack_id().to_owned(),
                spelling: text.to_string(),
                suggestion,
                span,
            });
        }

        TokenKind::Ident(self.interner.intern_normalized(text))
    }
}

/// Classify the distinct visible Unicode scripts of `text` (already
/// NFKC-normalized by `scan_identifier`).
///
/// Common and Inherited characters — digits, `_`, combining marks — carry no
/// script of their own and never count toward the mix, so `α_1` stays a
/// single-script name. Unassigned codepoints (`Script::Unknown`) are skipped
/// for the same reason. Han, Hiragana and Katakana form the UTS #39 Japanese
/// script group: one writing system, so `返す`, `もし` and `型チェック` are
/// not mixed, while `Latin + Han` or `Cyrillic + Katakana` still is. Returns
/// `Some` only when the name spans two or more scripts drawn from more than
/// one such system, sorted by name. This is an advisory screen, not a proof
/// that the name is visually confusable with another identifier.
fn mixed_script_names(text: &str) -> Option<Vec<String>> {
    let mut scripts: Vec<&'static str> = Vec::new();
    let mut outside_japanese_group = false;
    for c in text.chars() {
        let script = c.script();
        if matches!(
            script,
            unicode_script::Script::Common
                | unicode_script::Script::Inherited
                | unicode_script::Script::Unknown
        ) {
            continue;
        }
        let name = script.full_name();
        if !scripts.contains(&name) {
            scripts.push(name);
            outside_japanese_group |= !is_japanese_group_script(script);
        }
    }
    if scripts.len() < 2 || !outside_japanese_group {
        return None;
    }
    scripts.sort_unstable();
    Some(scripts.into_iter().map(str::to_owned).collect())
}

/// Return whether `script` belongs to the UTS #39 Japanese script group
/// (Han, Hiragana, Katakana), which Japanese names combine freely.
fn is_japanese_group_script(script: unicode_script::Script) -> bool {
    matches!(
        script,
        unicode_script::Script::Han
            | unicode_script::Script::Hiragana
            | unicode_script::Script::Katakana
    )
}

/// Return a locale-independent hint for explicitly recognized operator lookalikes.
/// `None` selects the generic unexpected-character diagnostic, not acceptance.
fn homoglyph_suggestion(c: char) -> Option<&'static str> {
    match c {
        '•' | '∙' => Some("⋅"),
        // `∘` is not an admitted product operator; suggest the exact Hadamard
        // glyph instead of treating visual similarity as equivalence.
        '∘' => Some("⊙"),
        // Norms remain method-shaped. Keep the hint independent of any
        // reader-locale pack so lexer behavior is stable across locales.
        '‖' | '∥' => Some(".rms_norm(...)"),

        // U+27C2 PERPENDICULAR looks like the `⊥` (U+22A5) default glyph.
        '⟂' => Some("⊥"),
        // Close ordering lookalikes outside the canonical `U+227A..U+227D`
        // family; suggest the canonical inclusive glyph.
        '⩽' => Some("≼"),
        '⩾' => Some("≽"),
        '⪯' => Some("≼"),
        '⪰' => Some("≽"),
        // N-ary square cup/cap operators are close extrema lookalikes;
        // suggest the canonical value-level square glyphs.
        '⨆' => Some("⊔"),
        '⨅' => Some("⊓"),
        // Heavy dingbat variants are not the exact conditional operator scalars.
        '✔' => Some("✓"),
        '✘' => Some("✗"),
        // U+22A7 MODELS looks like `⊨` (U+22A8 TRUE, type satisfaction).
        '⊧' => Some("⊨"),
        // U+22EF MIDLINE HORIZONTAL ELLIPSIS looks like the closed range glyph
        // `…` (U+2026) and is commonly produced by math/CJK PDF text extraction.
        '⋯' => Some("…"),
        _ => None,
    }
}

/// Make invisible controls explicit rather than embedding them in diagnostic prose.
fn diagnostic_char(c: char) -> String {
    if c.is_control() || is_bidi_control(c) {
        format!("U+{:04X}", c as u32)
    } else {
        format!("'{}'", c.escape_default())
    }
}

/// Recognize invisible Unicode bidirectional override/embedding/isolate controls (CVE-2021-42574).
///
/// Covers `U+202A`–`U+202E` (LRE, RLE, PDF, LRO, RLO) and `U+2066`–`U+2069` (LRI, RLI, FSI, PDI),
/// which are rejected everywhere in source code, comments, and literals.
#[must_use]
pub const fn is_trojan_bidi_control(c: char) -> bool {
    matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

/// Include directional format controls that `char::is_control` does not classify.
fn is_bidi_control(c: char) -> bool {
    is_trojan_bidi_control(c) || matches!(c, '\u{061C}' | '\u{200E}' | '\u{200F}')
}

// =============================================================================
// IDENTIFIER PREDICATES
// =============================================================================

/// Return whether a character can start a Faber identifier.
///
/// Faber follows Unicode XID start rules and additionally permits `_` for
/// conventional unused bindings and internal-style names.
fn is_ident_start(c: char) -> bool {
    unicode_ident::is_xid_start(c) || c == '_'
}

/// Return whether a character can continue a Faber identifier.
fn is_ident_continue(c: char) -> bool {
    (unicode_ident::is_xid_continue(c) && c != '·') || c == '_'
}

/// Map a Unicode superscript decimal digit (`⁰`–`⁹`) to its numeric value.
const fn superscript_digit_value(c: char) -> Option<u64> {
    match c {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

#[cfg(test)]
#[path = "scan_test.rs"]
mod scan_test;

#[cfg(test)]
#[path = "unsigned_integer_test.rs"]
mod unsigned_integer_test;
