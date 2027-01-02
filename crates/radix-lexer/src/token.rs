//! Token payloads, symbol handles, and source spans at the lexer/parser boundary.
//!
//! [`Token`] combines a classification with a half-open UTF-8 byte span into the
//! original source body. [`Symbol`] payloads require the matching [`crate::Interner`];
//! the source buffer is still needed for exact authored spelling. Numeric tokens
//! carry values, text handles, or both; textual literals retain undecoded payloads.
//! The scanner owns normalization, delimiter search, and error collection in `scan.rs`.
//!
//! [`TokenKind`] also supplies locale-independent keyword identities for parser
//! comparisons: source words lex as identifiers, then the keyword registry and reader
//! identity tables let `radix_parser` claim them in grammar slots. An enum variant's
//! presence does not imply that the scanner emits it or that a backend accepts it.
//!
//! These constructors and serializable data types do not validate span bounds,
//! symbol ownership, stream order, or lexical success. Scanner-produced streams are
//! source ordered and EOF terminated, with errors carried separately in `LexResult`.
//! `Error` is not a substitute for that error list. This module emits no diagnostics,
//! performs no I/O, and defines no file-format versioning policy; artifact readers
//! must validate their own transported tables and handles.

use serde::{Deserialize, Serialize};

/// Shared source-byte span representation used by lexer and diagnostic consumers.
///
/// The defining crate owns span operations; lexer spans are relative to the body
/// supplied for scanning, not to any stripped frontmatter or normalized spelling.
pub use radix_diagnostics::Span;

// =============================================================================
// TOKENS
// =============================================================================

/// One lexical item paired with its original source location.
///
/// Tokens never borrow source text directly. Payload text moves through
/// [`Symbol`] handles, and exact spelling remains available through the span
/// and original source buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Token {
    /// Classification and any parsed value or interned payload.
    ///
    /// Synthetic tokens may use parser identity variants not emitted as source tokens.
    pub kind: TokenKind,

    /// Half-open byte range in the original source body, including literal delimiters.
    ///
    /// Scanner EOF has an empty span at the end; no source-boundary check is made
    /// when constructing a token directly.
    pub span: Span,
}

impl Token {
    /// Pair a token kind with a span without validation or interning.
    ///
    /// Callers constructing synthetic tokens must supply meaningful source
    /// coordinates and keep any symbol payload tied to its corresponding interner.
    #[must_use]
    pub fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}

// =============================================================================
// SYMBOLS
// =============================================================================

/// Interned string handle local to one lexer result.
///
/// Symbols are cheap to copy and compare, but they are not globally meaningful.
/// Resolve them only with the [`Interner`](super::Interner) that produced the
/// token stream containing the symbol, or an index-preserving copy of that table.
///
/// The public tuple field `.0` is the zero-based `u32` table index. Zero is a
/// valid first entry, not a missing-value sentinel. Constructing or deserializing
/// a handle checks neither its range nor its table identity; `Interner::resolve`
/// panics for an out-of-range index and cannot detect an in-range foreign one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Symbol(pub u32);

// =============================================================================
// TOKEN KINDS
// =============================================================================

/// Scanner classifications and parser keyword-comparison identities.
///
/// Word-like variants below name Latin registry identities, not globally reserved
/// source words. The scanner emits `Ident` for keyword spellings and records
/// reader identities separately; glyph variants such as `Conversio` and `Verte`
/// can also be emitted directly. Reserved variants have no current scanner form.
///
/// Every symbol payload must resolve in the accompanying interner. Literal
/// contents omit delimiters, retain source escape sequences, and are not NFKC
/// normalized; empty payloads are ordinary values where a delimiter pair allows
/// them. A literal token alone does not prove termination or valid escapes:
/// scanners can retain partial payloads alongside `LexResult` errors.
/// A math constant glyph: an exact real number, not a binary float.
///
/// The parser reads it as a literal carrying [`Self::digits`], so each store
/// rounds it once into the receiving width, like any decimal literal; a `d64`
/// store rounds it to eight places.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MathAtom {
    /// `π` (U+03C0), the circle constant.
    Pi,
}

impl MathAtom {
    /// The source glyph.
    #[must_use]
    pub const fn glyph(self) -> char {
        match self {
            Self::Pi => 'π',
        }
    }

    /// The nearest `f64`.
    #[must_use]
    pub const fn value(self) -> f64 {
        match self {
            Self::Pi => std::f64::consts::PI,
        }
    }

    /// Thirty significant decimal digits: enough that rounding them once to
    /// any supported width gives the correctly rounded constant, and few
    /// enough that the scaled decimal mantissa fits an `i128`.
    #[must_use]
    pub const fn digits(self) -> &'static str {
        match self {
            Self::Pi => "3.14159265358979323846264338328",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TokenKind {
    // === Identifiers and literals ===
    /// NFKC-normalized identifier spelling, including words the parser may claim as keywords.
    Ident(Symbol),
    /// Standalone `_` marker with its interned spelling; distinct from an ordinary identifier.
    Underscore(Symbol),
    /// Unsigned integer magnitude through `u64::MAX`, parsed after removing separators.
    ///
    /// A leading minus is a separate token and later unary expression. This token
    /// establishes a magnitude, not a signed type or acceptance by a bounded consumer.
    Integer(u64),
    /// Integer magnitude beyond `u64`, retained as interned, separator-free digit text.
    ///
    /// Radix literals retain a lowercase `0x`, `0o`, or `0b` prefix; decimal digits
    /// have no prefix. Later parsing and typechecking choose the numeric domain and
    /// its range. This is not an already allocated arbitrary-precision value.
    BigInteger(Symbol),
    /// Mathematical infinity glyph `∞` (U+221E), widthless and type-independent.
    Infinity,
    /// A math constant glyph (`π`), always this token and never a name.
    MathAtom(MathAtom),
    /// Decimal float carrying both an `f64` approximation and exact cleaned source text.
    ///
    /// The scanner rejects decimal overflow to infinity and a nonzero significand
    /// rounded to zero. Later decimal consumers can use the text rather than deriving
    /// an exact decimal value from the binary approximation.
    FloatText {
        /// Binary floating-point approximation used by binary-float consumers.
        value: f64,
        /// Separator-free decimal spelling, retaining the authored exponent marker and sign.
        text: Symbol,
    },
    /// Raw double-quoted or guillemet-delimited string contents, without delimiters.
    ///
    /// Escapes remain authored; an empty literal stores empty text. Consult the
    /// original source at the span to distinguish short from block delimiters.
    /// Unterminated literals can retain a partial payload alongside lexical errors.
    String(Symbol),
    /// Raw single-quoted ASCII-literal contents, without quotes or normalization.
    ///
    /// This token does not prove ASCII range or escape validity; `ascii_literal`
    /// owns those checks. Unterminated payloads can be retained with an error.
    AsciiString(Symbol),
    /// Raw backtick-delimited `forma` template contents, possibly multiline or empty.
    ///
    /// Escapes and placeholders remain in the payload for later interpretation;
    /// the scanner validates escapes only after finding a closing delimiter.
    BacktickString(Symbol),
    /// Raw pipe-delimited byte-literal text, without pipes; `||` stores empty text.
    ///
    /// Whitespace and authored hexadecimal spelling remain intact. Hex-pair
    /// validation belongs to `byte_literal`, not to this token's construction.
    BytesString(Symbol),
    /// Raw slash-delimited regex body, without slashes or escape decoding.
    ///
    /// The scanner opens this only after a regex type identifier or standalone `_`,
    /// not in arbitrary operand position; member-access identifiers are excluded.
    /// Escaped slashes remain authored for the regex consumer. An empty body is an
    /// error token instead; an unterminated body may be retained with a diagnostic.
    RegexString(Symbol),

    // === Keywords: Declarations ===
    /// Keyword identity `columna` for a column declaration within a schema.
    Columna,
    /// Keyword identity `discretio` for a tagged-union declaration.
    Discretio,
    /// Keyword identity `fixum` for immutable declarations and binding mutability.
    Fixum,
    /// Keyword identity `functio` for a function declaration.
    Functio,
    /// Keyword identity `genus` for a class-like declaration.
    Genus,
    /// Keyword identity `iuncta` for type-name and constructor slots.
    Iuncta,
    /// Keyword identity `implendum` for an interface declaration.
    Implendum,
    /// Keyword identity `importa` for an import declaration.
    Importa,
    /// Keyword identity `magnitudo` for size declarations and size-parameter syntax.
    Magnitudo,
    /// Keyword identity `signatus` for signed-integer generic parameter markers.
    Signatus,
    /// Keyword identity `insignatus` for unsigned-integer generic parameter markers.
    Insignatus,
    /// Keyword identity `bits` for raw-bits generic parameter markers.
    Bits,
    /// Keyword identity `verbum` for word generic parameter markers.
    Verbum,
    /// Keyword identity `pagina` for page-aligned buffer generic parameter markers.
    Pagina,
    /// Keyword identity `modulus` in type-name syntax.
    Modulus,
    /// Keyword identity `ordo` for an enumeration declaration.
    Ordo,
    /// Test-owned keyword identity `proba` for a test declaration.
    Proba,
    /// Test-owned keyword identity `probandum` for a test group.
    Probandum,
    /// Keyword identity `sit` for an inferred immutable local declaration.
    Sit, // inferred immutable local; sugar for `fixum _`
    /// Keyword identity `schema` for a relational schema declaration.
    Schema,
    /// Keyword identity `typus` for a type alias declaration.
    Typus,
    /// Keyword identity `varia` for mutable declarations and binding mutability.
    Varia,
    // === Keywords: Modifiers ===
    /// Keyword identity `ceteri` for rest patterns or parameters.
    Ceteri,
    /// Keyword identity `errata` for a named function error-output modifier.
    Errata,
    /// Keyword identity `exitus` for an entry or function exit modifier.
    Exitus,
    /// Keyword identity `generis`, retained for genus-member handling and retired-syntax
    /// diagnostics.
    Generis,
    /// Keyword identity `iacit` for a throwing function modifier.
    Iacit,
    /// Keyword identity `immutata` for a trailing function-signature modifier.
    Immutata,
    /// Keyword identity `interna` for visibility in import, annotation, or member slots.
    Interna,
    /// Keyword identity `captura` for a capturing closure/function-type modifier (`en: capture`).
    Captura,
    /// Keyword identity `optiones` for a named function options modifier.
    Optiones,
    /// Keyword identity `privata` for visibility claims and removed-syntax diagnostics.
    Privata,
    /// Keyword identity `protecta` in annotation-name slots.
    Protecta,
    /// Keyword identity `publica` for visibility in import, annotation, or member slots.
    Publica,
    /// Keyword identity `purus` for an effect-free callable modifier (`en: pure`).
    Purus,
    // === Keywords: Control flow ===
    /// Keyword identity `apud` in control-flow syntax.
    Apud,
    /// Keyword identity `casu` for a case arm or pattern guard.
    Casu,
    /// Keyword identity `ceterum` for a default arm.
    Ceterum,
    /// Keyword identity `custodi` for a guard statement.
    Custodi,
    /// Keyword identity `discerne` for pattern-based dispatch.
    Discerne,
    /// Keyword identity `elige` for switch-style dispatch.
    Elige,
    /// Keyword identity `ergo` joining a compact statement body, not a closure body.
    Ergo, // compact statement-body joint only
    /// Keyword identity `fac` for a do block.
    Fac,
    /// Keyword identity `itera` in iteration syntax.
    Itera,
    /// Keyword identity `secus` for an else branch.
    Secus,
    /// Keyword identity `si` for an if branch.
    Si,
    /// Keyword identity `sin` for an else-if branch.
    Sin,
    /// Keyword identity `ubi` opening a prefix value conditional.
    Ubi,
    // === Keywords: Transfer ===
    /// Keyword identity `perge` for continuing a loop.
    Perge,
    /// Keyword identity `redde` for returning a value or control.
    Redde,
    /// Keyword identity `rumpe` for breaking a loop.
    Rumpe,
    /// Keyword identity `tacet` for a no-op statement.
    Tacet,
    // === Keywords: Error handling ===
    /// Keyword identity `adfirma` for an assertion statement.
    Adfirma,
    /// Keyword identity `cape` in error-handler syntax.
    Cape,
    /// Keyword identity `capta`, introducing error capture.
    Capta,
    /// Keyword identity `iace` for throwing an error.
    Iace,
    /// Keyword identity `mori` for panic syntax.
    Mori,
    /// Keyword identity `requirit` for a requirement statement.
    Requirit,
    /// Keyword identity `reice` for a rejection statement.
    Reice,
    // === Keywords: Async ===
    /// Keyword identity `cede` for yield syntax.
    Cede,
    /// Keyword identity `clausura` for a closure expression.
    Clausura,
    /// Annotation identity `cursor`; source spellings remain identifiers.
    Cursor,
    /// Annotation identity `futura`; source spellings remain identifiers.
    Futura,
    /// Keyword identity `fiet` in a callable-posture signature slot.
    Fiet,
    /// Keyword identity `fiunt` in a callable-posture signature slot.
    Fiunt,
    /// Keyword identity `flumen` in a callable-posture signature slot.
    Flumen,
    /// Keyword identity `exspecta` for an await-and-discard operation.
    Exspecta,
    // === Keywords: Annotation families ===
    /// Annotation-modifier identity `brevis`, used for a short CLI option spelling.
    Brevis,
    /// Annotation identity `cli` for command-line entry metadata.
    Cli,
    /// Annotation-modifier identity `descriptio` for descriptive text.
    Descriptio,
    /// Keyword identity `fragment` for annotation-name or kernel-mode slots.
    Fragment,
    /// Annotation identity `imperium` for command metadata.
    Imperium,
    /// Keyword identity `intutus` for the kernel tier allowing unproven index-check removal.
    Intutus,
    /// Keyword identity `laxus` for the kernel tier allowing relaxed floating-point math.
    Laxus,
    /// Annotation-modifier identity `longum`, used for a long CLI option spelling.
    Longum,
    /// Annotation-modifier identity `lane`, also retained for removed kernel-binding diagnostics.
    Lane,
    /// Annotation-modifier identity `nomen` for a name.
    Nomen,
    /// Annotation identity `nondum` for not-yet-implemented metadata.
    Nondum,
    /// Keyword identity `nucleum` in kernel declaration or annotation syntax.
    Nucleum,
    /// Annotation identity `operandus` for a command-line operand.
    Operandus,
    /// Annotation identity `optio` for a command-line option.
    Optio,
    /// Annotation identity `radix` for legacy compiler directives (deprecated alias of `faber`).
    Radix,
    /// Annotation identity `faber` for language-owned compiler, policy, and deprecation directives.
    Faber,
    /// Annotation-modifier identity `ubique` for a global CLI option or operand.
    Ubique,
    // === Keywords: Boolean/null ===
    /// Keyword identity `falsum` for the false literal.
    Falsum,
    /// Keyword identity `nulla`, representing the null literal.
    Nulla,
    /// Keyword identity `verum` for the true literal.
    Verum,
    // === Keywords: Logical operators ===
    /// Keyword identity `aut` in logical-operator syntax.
    Aut,
    /// Keyword identity `est` in equality or type-test syntax.
    Est,
    /// Keyword identity `et` for logical conjunction or arm-pattern separation.
    Et,
    /// Keyword identity `non` for logical negation.
    Non,
    /// Keyword identity `vel` in logical-operator syntax.
    Vel,
    // === Keywords: Objects ===
    /// Keyword identity `ego` for a self expression.
    Ego,
    /// Keyword identity `finge` for object construction.
    Finge,
    /// Keyword identity `implet` for interface implementation in a genus header.
    Implet,
    // === Keywords: Type operations ===
    /// Conversion glyph `↦`, also the identity used by conversion annotations.
    Conversio, // ↦
    /// Elementwise shaped conversion arrow `↠`.
    ConversioShaped, // ↠ U+21A0
    /// Postfix type-ascription glyph `∷`, also the identity used by `verte` annotations.
    Verte, // ∷ postfix ascription
    // === Keywords: Output ===
    /// Keyword identity `mone` in output-statement syntax.
    Mone,
    /// Keyword identity `nota` in output-statement syntax.
    Nota,
    /// Keyword identity `scribe`, registered as an alias of `nota`.
    Scribe,
    /// Keyword identity `vide` in output-statement syntax.
    Vide,
    // === Keywords: Entry points ===
    /// Keyword identity `ad` in route expressions or annotations.
    Ad,
    /// Keyword identity `argumenta` in entry, function, parameter, or member syntax.
    Argumenta,
    /// Keyword identity `incipit` for an entry declaration.
    Incipit,
    // === Keywords: Misc ===
    /// Keyword identity `de` for a parameter passing mode.
    De,
    /// Keyword identity `ex` in declaration and import syntax.
    Ex,
    /// Keyword identity `in` in mutable-cell syntax.
    In,
    /// Keyword identity `own` for an ownership parameter mode.
    Own,
    /// Keyword identity `copy` for a copying parameter mode.
    Copy,
    /// Keyword identity `axis` marking an axis index in a signature or call.
    Axis,
    /// Keyword identity `lege` for a builtin input call.
    Lege,
    /// Keyword identity `lineam` for a builtin line-input call.
    Lineam,
    /// Keyword identity `omnia` in declaration-marker or reduction-operator slots.
    Omnia,
    /// Keyword identity `gregatim` for the `fac` modifier (en `batch`).
    Gregatim,
    /// Keyword identity `machina` for the device-region modifier after `fac`.
    Machina,
    /// `idonea` (en `eligible`): active execution permits proved device variants.
    Idonea,
    Praefixum,
    /// Keyword identity `insere` for build-time file embedding in an initializer.
    Insere,
    /// Keyword identity `scriptum` for a builtin formatted-text call.
    Scriptum,
    /// Keyword identity `sparge` for a spread expression.
    Sparge,
    /// Keyword identity `ut` for an alias marker.
    Ut,
    /// Keyword identity `via` in conversion hints and reduction or scan heads.
    Via,
    // === Keywords: Ranges ===
    /// Keyword identity `ab` for an iteration mode.
    Ab,
    /// Keyword identity `ante` for an exclusive range bound.
    Ante,
    /// Keyword identity `per` in range and iteration syntax.
    Per,
    /// Keyword identity `usque` for an inclusive range bound.
    Usque,
    // === Keywords: Testing ===
    /// Test-owned keyword identity `erratur` for an expected failure.
    Erratur,
    /// Test-owned keyword identity `fragilis` for a flaky test modifier.
    Fragilis,
    /// Test-owned keyword identity `futurum` for a pending test.
    Futurum,
    /// Keyword identity `metior` in test-annotation slots.
    Metior,
    /// Keyword identity `omitte` in test-annotation or skip-modifier slots.
    Omitte,
    /// Test-owned keyword identity `postpara` for synchronous teardown.
    Postpara,
    /// Test-owned keyword identity `postparabit` for asynchronous teardown.
    Postparabit,
    /// Test-owned keyword identity `praepara` for synchronous setup.
    Praepara,
    /// Test-owned keyword identity `praeparabit` for asynchronous setup.
    Praeparabit,
    /// Test-owned keyword identity `repete` for repetition.
    Repete,
    /// Keyword identity `solum` in test-annotation slots.
    Solum,
    /// Test-owned keyword identity `solum_in` for a target filter.
    SolumIn,
    /// Keyword identity `tag` in test-annotation slots.
    Tag,
    /// Test-owned keyword identity `temporis` for a timeout.
    Temporis,
    // === Declaration markers (post-name) ===
    /// Keyword identity `sponte` for a post-name declaration marker.
    Sponte,

    // === Punctuation ===
    /// Opening `(` delimiter for grouping or calls.
    LParen, // (
    /// Closing `)` delimiter.
    RParen, // )
    /// Opening `{` delimiter for blocks or records.
    LBrace, // {
    /// Closing `}` delimiter.
    RBrace, // }
    /// Opening `[` delimiter for indexing or collections.
    LBracket, // [
    /// Closing `]` delimiter.
    RBracket, // ]
    /// Comma `,` separator.
    Comma, // ,
    /// Colon `:` separator; grammar determines its role.
    Colon, // :
    /// Semicolon `;` punctuation, not a newline-trivia token.
    Semicolon, // ;
    /// Member-access dot `.`; ASCII repeated dots are not combined into range tokens.
    Dot, // .
    /// Arrow `→` used by signatures, arms, and finite function spaces.
    Arrow, // →
    /// Binary relation domain arrow `↔`.
    RelationArrow,
    /// Exit/recovery arrow `⇥`, distinct from conversion or assignment.
    ExitArrow, // ⇥
    /// Default-channel marker `⊥` following a conversion target.
    UpTack, // ⊥ default channel (D17.7)
    /// Value-conditional then marker `✓`.
    Check, // ✓ value conditional then-marker (D4.5)
    /// Value-conditional else marker `✗`.
    Ballot, // ✗ value conditional else-marker (D4.5)
    /// Format operator `¶`.
    Pilcrow, // ¶ format operator (D2.1)
    /// Inline union glyph `∪`.
    Cup, // ∪ inline union
    /// Inline intersection glyph `∩`.
    Cap, // ∩ inline intersection
    /// Set difference glyph `∖` (`U+2216`).
    SetMinus, // ∖ set difference
    /// Annotation introducer `@`.
    At, // @

    // === Membership & inclusion glyphs (no ASCII or word spelling) ===
    /// Membership glyph `∈`; has no ASCII alias in the scanner.
    ElementOf, // ∈ membership over a range or collection
    /// Non-membership glyph `∉`; has no ASCII alias in the scanner.
    NotElementOf, // ∉ non-membership over a range or collection
    /// Reverse membership glyph `∋` (`U+220B`); has no ASCII alias in the scanner.
    ContainsMember, // ∋ reverse membership (carrier on the left)
    /// Negated reverse membership glyph `∌` (`U+220C`); has no ASCII alias in the scanner.
    NotContainsMember, // ∌ negated reverse membership (carrier on the left)
    /// Strict subset glyph `⊂` (`U+2282`); has no ASCII alias in the scanner.
    Subset, // ⊂ strict subset / sub-interval
    /// Subset-or-equal glyph `⊆` (`U+2286`); has no ASCII alias in the scanner.
    SubsetEq, // ⊆ subset or equal / sub-interval or equal
    /// Strict superset glyph `⊃` (`U+2283`); has no ASCII alias in the scanner.
    Supset, // ⊃ strict superset / super-interval
    /// Superset-or-equal glyph `⊇` (`U+2287`); has no ASCII alias in the scanner.
    SupsetEq, // ⊇ superset or equal / super-interval or equal

    // === Operators ===
    /// Plus `+`; operator admission is decided by the parser.
    Plus, // +
    /// Minus `-`, including a separate unary sign before numeric tokens.
    Minus, // -
    /// Asterisk `*`; grammar distinguishes multiplication and wildcard uses.
    Star, // *
    /// Division slash `/` when the contextual regex-body opener does not apply.
    Slash, // /
    /// True-division glyph `÷`.
    Obelus, // ÷ U+00F7 true division

    // === Prefix radicals (radical-glyphs family) ===
    /// Prefix square-root glyph `√`, not a keyword identity.
    RadicalSqrt, // √ U+221A prefix square root (never a keyword)
    /// Prefix real cube-root glyph `∛`, not a keyword identity.
    RadicalCbrt, // ∛ U+221B prefix real cube root (never a keyword)
    /// Prefix fourth-root glyph `∜`, not a keyword identity.
    RadicalFourth, // ∜ U+221C prefix fourth root (never a keyword)

    /// Remainder operator `%`.
    Percent, // %
    /// Bitwise conjunction glyph `∧`.
    BitwiseAnd, // ∧
    /// Bitwise disjunction glyph `∨`.
    BitwiseOr, // ∨
    /// Bitwise exclusive-or glyph `⊻`.
    BitwiseXor, // ⊻
    /// Bitwise complement glyph `∼` (`U+223C`).
    BitwiseNot, // ∼
    /// Logical negation glyph `¬` (`U+00AC`).
    LogicalNot, // ¬
    /// Bitwise left-shift glyph `⇐`.
    BitwiseShl, // ⇐
    /// Bitwise right-shift glyph `⇒`.
    BitwiseShr, // ⇒
    /// Copy-into glyph `⇇`, distinct from ordinary assignment.
    Transfer, // ⇇ U+21C7 copy-into operator (never a keyword)
    /// Sink-into glyph `⇜`, distinct from copy-into.
    SinkInto, // ⇜ U+21DC sink-into operator (never a keyword)
    /// Standalone `!`; adjacent `.`, `[`, or `(` instead forms a compound token.
    Bang, // !
    /// Standalone `?`; adjacent `.`, `[`, or `(` instead forms a compound token.
    Question, // ?

    // === Glyph products (tensor-glyphs family) ===
    /// Canonical inner-product glyph `⋅`; later types distinguish dot, matrix, and vector products.
    MiddleDot, // ⋅ U+22C5 DOT OPERATOR inner product
    /// Cross-product glyph `×`.
    Cross, // × U+00D7 cross product (3-vectors)
    /// Outer/Kronecker-product glyph `⊗`.
    CircledTimes, // ⊗ U+2297 outer / Kronecker product
    /// Elementwise-product glyph `⊙`.
    CircledDot, // ⊙ U+2299 Hadamard / elementwise product
    /// Elementwise-division glyph `⊘`.
    CircledDivide, // ⊘ U+2298 Hadamard / elementwise divide

    // === Infix extrema (minmax-infix-glyphs family) ===
    /// Infix maximum glyph `⊔`.
    Maximum,
    /// Infix minimum glyph `⊓`.
    Minimum,

    // === Postfix tensor transpose (tensor-glyphs family) ===
    /// Postfix transpose glyph `⊺` (U+22BA).
    Transpose, // ⊺ U+22BA rank-2 postfix transpose sugar
    /// Postfix imaginary glyph `ⅈ` (U+2148).
    Imaginary,
    /// Postfix superscript integer power exponent (`⁰`–`⁹`, optional leading `⁻`).
    SuperscriptInt {
        /// Whether a leading superscript minus (`⁻`, U+207B) was authored.
        negative: bool,
        /// Unsigned exponent magnitude (`0..=u64::MAX`).
        value: u64,
    },

    // === Generic retired operator glyph ===
    /// Retired operator glyph retained for clean parser recovery and fix-it diagnostics.
    ///
    /// Produced by [`crate::DEPRECATED_GLYPHS`] once `edition >= retired`.
    RetiredGlyph {
        /// Canonical operator slot used by the parser for clean recovery.
        canonical: crate::CanonicalGlyphToken,
        /// Registered diagnostic code reported at `Error` severity with its fix-it.
        id: radix_diagnostics::DiagnosticId,
    },

    // === Postfix gradient selection (tensor-glyphs family) ===
    /// Postfix gradient-selection glyph `∇`.
    Nabla, // ∇ U+2207 postfix gradient operator: `call(...) ∇ [places]`

    // === Reduction glyph heads ===
    /// Sum reduction glyph head `∑` (`U+2211`, `reducta via summa`).
    Sigma, // ∑ U+2211
    /// Product reduction glyph head `∏` (`U+220F`, `reducta via factum`).
    Pi, // ∏ U+220F
    /// Universal quantifier / all reduction glyph head `∀` (`U+2200`, `reducta via omnia`).
    ForAll, // ∀ U+2200
    /// Existential quantifier / any reduction glyph head `∃` (`U+2203`, `reducta via quilibet`).
    Exists, // ∃ U+2203

    // === Comparison ===
    /// ASCII equals `=`; grammar selects declaration or operator use.
    Eq, // =
    /// Ordinary assignment arrow `←`.
    Assign, // ←
    /// Await-assignment arrow `↢`.
    AwaitAssign, // ↢ U+21A2
    /// Conversion-assignment arrow `↤`.
    ConversioAssign, // ↤ U+21A4
    /// Elementwise shaped conversion-assignment arrow `↞`.
    ConversioShapedAssign, // ↞ U+219E
    /// Exact-equality glyph `≡`, not a pair of ASCII equals signs.
    EqEq, // ≡
    /// Reserved equality variant with no current scanner spelling.
    EqEqEq, // reserved; no source form
    /// Promoted-exact equality glyph `≅`.
    ApproxEq, // ≅ promoted-exact
    /// Promoted-exact inequality glyph `≇`.
    ApproxNotEq, // ≇ promoted-exact negation
    /// Tolerance-comparison equality glyph `≈`.
    FuzzyEq, // ≈ tolerance compare
    /// Tolerance-comparison inequality glyph `≉`.
    FuzzyNotEq, // ≉ tolerance compare negation
    /// Exact-inequality glyph `≢`.
    BangEq, // ≢
    /// Type satisfaction glyph `⊨` (`U+22A8`, `TRUE`).
    Satisfies, // ⊨
    /// Negated type satisfaction glyph `⊭` (`U+22AD`, `NOT TRUE`).
    NotSatisfies, // ⊭
    /// Reserved inequality variant with no current scanner spelling.
    BangEqEq, // reserved; no source form
    /// Strict less-than glyph `≺`.
    Lt, // ≺
    /// Strict greater-than glyph `≻`.
    Gt, // ≻
    /// ASCII `<` used as a generic delimiter; comparison admission belongs to the parser.
    LtAscii, // < generic delimiter (legacy comparison during migration)
    /// ASCII `>` used as a generic delimiter; comparison admission belongs to the parser.
    GtAscii, // > generic delimiter (legacy comparison during migration)
    /// Less-than-or-equal glyph `≼`.
    LtEq, // ≼
    /// Greater-than-or-equal glyph `≽`.
    GtEq, // ≽
    /// Whole-shape strict below glyph `⊏` (`U+228F`).
    SquareBelow, // ⊏ U+228F
    /// Whole-shape below-or-equal glyph `⊑` (`U+2291`).
    SquareBelowEq, // ⊑ U+2291
    /// Whole-shape strict above glyph `⊐` (`U+2290`).
    SquareAbove, // ⊐ U+2290
    /// Whole-shape above-or-equal glyph `⊒` (`U+2292`).
    SquareAboveEq, // ⊒ U+2292

    // === Postfix increment/decrement (statement-only) ===
    /// Postfix increment glyph `↑`; statement-only admission is enforced after scanning.
    PostInc, // ↑
    /// Rounding opener `⌊`, paired by the parser with a floor or ceiling closer.
    FloorOpen, // ⌊ (U+230A)
    /// Rounding closer `⌋`.
    FloorClose, // ⌋ (U+230B)
    /// Rounding opener `⌈`.
    CeilOpen, // ⌈ (U+2308)
    /// Rounding closer `⌉`, including nearest rounding when paired with `⌊`.
    CeilClose, // ⌉ (U+2309)
    /// Postfix decrement glyph `↓`; statement-only admission is enforced after scanning.
    PostDec, // ↓

    // === Sort key triangles (postfix direction and missing-value placement) ===
    /// Ascending, absent values last: `▲` (`U+25B2`).
    TriangleUpFilled, // ▲ U+25B2
    /// Descending, absent values last: `▼` (`U+25BC`).
    TriangleDownFilled, // ▼ U+25BC
    /// Ascending, absent values first: `△` (`U+25B3`).
    TriangleUpHollow, // △ U+25B3
    /// Descending, absent values first: `▽` (`U+25BD`).
    TriangleDownHollow, // ▽ U+25BD

    // === Optional chaining ===
    /// Adjacent `?[` optional indexing joint, including the opening bracket.
    QuestionBracket, // ?[
    /// Adjacent `?(` optional call joint, including the opening parenthesis.
    QuestionParen, // ?(
    /// Adjacent `![` required indexing joint, including the opening bracket.
    BangBracket, // ![
    /// Adjacent `!(` required call joint, including the opening parenthesis.
    BangParen, // !(

    // === Optional coalescing ===
    /// Expression-position optional coalescing glyph `⁇` (`U+2047`); the word
    /// `vel` (en `coalesce`) is the localized spelling of the same tier.
    Coalesce, // ⁇ U+2047 DOUBLE QUESTION MARK

    // === Range ===
    /// Exclusive range glyph `‥`, one Unicode scalar rather than ASCII `..`.
    DotDot, // ‥ exclusive
    /// Inclusive range glyph `…`, one Unicode scalar rather than ASCII `...`.
    Ellipsis, // … inclusive

    // === Therefore joint (glyph; never a keyword / pack row) ===
    /// Expression-body joint `∴`, also used by compact closures.
    Therefore, // ∴ expression-return or closure joint

    // === Comments and trivia ===
    /// Hash-comment contents without `#` or trailing whitespace, interned raw.
    ///
    /// The scanner admits hashes at line start as `LineComment` and hashes after
    /// code as `InlineLineComment`; the parser decides whether the latter is at
    /// a legal statement or block-opener boundary.
    LineComment(Symbol), // #
    /// Hash comment following code on the same logical line.
    InlineLineComment(Symbol), // trailing #
    /// Line-break trivia outside literal payloads; LF, CR, and CRLF each yield one token.
    ///
    /// CRLF retains a two-byte span rather than rewriting the source. Literal-internal
    /// newlines are not emitted separately. Both comments and newlines are trivia.
    Newline, // \n (or \r\n normalized to one token)

    // === Special ===
    /// Terminal end-of-input sentinel; scanner output has exactly one at the final empty span.
    Eof,
    /// Recovery token for source that could not be classified as an admitted token.
    ///
    /// Details live in the accompanying lexical diagnostics. Not every lexical error
    /// emits this kind: malformed delimited literals can retain their literal kind.
    Error,
}

impl TokenKind {
    /// Return whether this token carries source comment text.
    ///
    /// True for `LineComment` and `InlineLineComment`, even when the stored
    /// payload is empty. Newline trivia is not a comment; payload handles are
    /// not resolved here.
    #[must_use]
    pub fn is_comment(&self) -> bool {
        matches!(
            self,
            TokenKind::LineComment(_) | TokenKind::InlineLineComment(_)
        )
    }

    /// Classify comment or newline trivia without resolving any payload.
    ///
    /// True for line comments (including inline comments) and `Newline`.
    /// EOF and recovery tokens are not trivia. Parser navigation may retain
    /// trivia at structural boundaries even when grammar lookahead skips it;
    /// this predicate does not attach ownership.
    #[must_use]
    pub fn is_trivia(&self) -> bool {
        matches!(
            self,
            TokenKind::LineComment(_) | TokenKind::InlineLineComment(_) | TokenKind::Newline
        )
    }
}

#[cfg(test)]
#[path = "token_test.rs"]
mod tests;
