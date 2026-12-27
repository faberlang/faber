//! Token-to-syntax parsing for one Faber source body.
//!
//! This crate owns recursive-descent grammar dispatch, token navigation, syntax-local node IDs,
//! trivia retention, structured parse diagnostics, and recovery. The grammar is split among
//! `decl`, `stmt`, `expr`, `types`, and `pattern`; `claim` checks comment ownership after parsing.
//! Source loading and frontmatter removal belong to the caller, tokenization to `radix_lexer`,
//! and name resolution, AST-to-HIR lowering, and typechecking to `radix_semantic`.
//!
//! [`parse`] and [`parse_with_options`] consume a [`LexResult`]: source-ordered tokens terminated
//! by EOF, their matching [`Interner`], and reader keyword/type identity tables. Output is a
//! [`ParseResult`] containing untyped [`Program`] syntax, diagnostics, and the interner extended
//! with parser-created names. Symbols must travel with that interner; spans retain the lexer's
//! source byte coordinates. Node IDs are local to this parse, not persistent source identities.
//!
//! Grammar lookahead normally skips comments and newlines; raw navigation preserves them at
//! statement and structural-end boundaries or enforces same-line rules. Speculative alternatives
//! rewind position, node allocation, and diagnostics, so allocation follows committed construction
//! order rather than source order. The name pre-scans collect candidates, not resolved types.
//!
//! Any lexical error prevents syntax construction. Syntax errors accumulate while recovery seeks
//! statement or block boundaries; resource-budget exhaustion stops further descent and enclosing
//! parse loops. A recovered tree can omit or retain partial constructs and is not an admission
//! proof for code generation. Diagnostics are returned as data, never printed here. Parsing owns
//! only in-memory state: it reads no files and launches no processes.
//!
//! `radix_syntax` defines the output model. The front end in `radix_module::driver` carries parse
//! diagnostics forward and filters recovered items before semantic analysis; analyzed HIR, not
//! this syntax tree alone, is the later backend boundary.

mod c_family_recovery;
mod claim;
mod decl;
mod deprecation;
mod error;
mod expr;
mod expr_blocks;
mod expr_json;
mod pattern;
mod stmt;
mod types;

/// Retired writable-local declaration words (e.g. `var`), shared with semantic checks.
pub use decl::RETIRED_VAR_WORDS;
/// Edition-gated syntax deprecation evaluation helpers.
pub use deprecation::{SyntaxLifecycleOutcome, evaluate_deprecation_spec};
/// Diagnostic data defined in `error`; error categories are owned by `radix_diagnostics`.
pub use error::{ParseError, ParseErrorKind};

use radix_diagnostics::{DiagnosticFix, DiagnosticId, FixApplicability, PhaseErrorKind};
use radix_lexer::{
    DeprecatedSpellingEntry, DeprecatedSpellingUse, DeprecatedSpellingUseKind, Interner, KeywordId,
    KeywordOwner, KeywordScope, KeywordSurfaceMode, LexResult, Span, Symbol, Token, TokenKind,
    keyword_allowed_as_ident, lookup_keyword_spec,
};
use radix_syntax::{CommentLine, Ident, Newline, NodeId, Program, RegionDecl, Trivia};
use std::collections::{HashMap, HashSet};

/// Syntax, diagnostics, and symbol storage returned for one source body.
///
/// A present tree is not necessarily a successful parse: recovery retains useful syntax alongside
/// errors. [`ParseResult::success`] tests syntactic acceptance only, not name resolution or typing.
/// Consumers inspecting recovered syntax must retain its diagnostics and keep the tree paired
/// with this result's interner; the module driver filters affected items before further analysis.
pub struct ParseResult {
    /// Untyped syntax, including an empty statement list for an empty source body.
    ///
    /// [`parse_with_options`] returns `None` on lexical failure and `Some` after parsing, even
    /// when recovery or a resource budget left the tree incomplete. Presence is not acceptance.
    pub program: Option<Program>,

    /// Accumulated syntax diagnostics, or converted lexical errors when parsing did not start.
    ///
    /// Empty means this phase reported no errors. Entries preserve their spans and named facts;
    /// they are not sorted here and may include post-parse comment-placement findings.
    pub errors: Vec<ParseError>,

    /// Symbol table for tokens and syntax, including names interned during parsing.
    ///
    /// Identifiers, literal payloads, and comments containing symbols must be resolved against
    /// this table, not an independently created interner with numerically similar handles.
    pub interner: Interner,

    /// Deprecated keyword and type spellings claimed during parsing, in encounter order.
    pub deprecated_spellings: Vec<DeprecatedSpellingUse>,

    /// Byte spans of `@ radix` annotation root names (deprecated alias of `@ faber`), in order.
    pub deprecated_radix_annotations: Vec<Span>,

    /// Non-fatal syntax advisories, including edition-gated deprecations.
    pub syntax_deprecations: Vec<ParseError>,
}

impl ParseResult {
    /// Whether a tree is present and this result contains no errors.
    ///
    /// A successful empty program returns `true`. This does not run semantic analysis or prove
    /// that any target can emit the program; lexer advisories are not carried in this result.
    #[must_use]
    pub fn success(&self) -> bool {
        self.program.is_some() && self.errors.is_empty()
    }
}

/// Maximum simultaneously budgeted grammar levels, inclusive.
///
/// Recursive descent can spend many Rust frames per source nesting level. The shared `nested`
/// guard admits levels through this value and reports `nesting_too_deep` on the next entry,
/// stopping further descent. Expression, type, block, JSON, binding-pattern, and figure parsing
/// use it, including recursive paths that do not re-enter the expression entry point.
///
/// This is a grammar counter, not a byte count or a universal stack-size guarantee. Rejection and
/// admitted-tree walker checks live in `nesting_budget_test.rs`; stack usage on other build
/// profiles or host stacks is not verified here.
pub const MAX_PARSE_DEPTH: u32 = 32;

/// Cursor position, syntax-ID frontier, and diagnostic lengths saved for local rollback.
type Checkpoint = (usize, NodeId, usize, usize, usize, usize, usize);

/// State a speculative grammar alternative must refund if abandoned.
struct SpeculationMark {
    checkpoint: Checkpoint,
    folded_operators: usize,
    budget_exhausted: bool,
    budget_diagnostic: Option<ParseError>,
    null_type_value_bindings: HashSet<String>,
    paren_expr_depth: u32,
    bodyless_function_pending: bool,
    head_under_authored_annotations: bool,
}

/// Maximum charged folds within one outermost expression parse, inclusive.
///
/// Loop-built binary, type-test, and postfix chains can deepen the output tree without
/// deepening the parser's recursive call stack. Construction and postfix-lookahead sites charge
/// `charge_fold`; the next charge past this value reports `expression_too_long` and exhausts the
/// parse budget. Nested expression calls share the root's count, which resets only when no
/// expression context is open. Bare `restore` does not refund charges; a discarded
/// `speculate` alternative does.
///
/// This complements [`MAX_PARSE_DEPTH`] to constrain trees later traversed by the syntax walker
/// (`radix_syntax::MAX_VISIT_DEPTH`); it is not a limit on all tokens or nodes in a file.
pub const MAX_PARSE_OPERATORS: usize = 512;

/// Owned, single-use token cursor and shared state for the grammar subparsers.
///
/// Prefer [`parse_with_options`] for lexer output: it preserves reader identity tables and
/// handles lexical failures. [`Parser::new`] is the lower-level registry-direct constructor.
/// [`Parser::parse_program`] transfers the diagnostics and interner out; discard the parser
/// afterward rather than trying to parse a second program with its drained symbol table.
///
/// Subparsers share one cursor, error buffer, node allocator, and resource budget so recovery,
/// source spans, and trivia handling agree across grammar boundaries. Context flags describe
/// independent facts rather than mutually exclusive parser states.
#[allow(clippy::struct_excessive_bools)] // WHY: parser context carries independent state predicates across subparsers.
pub struct Parser {
    /// Lexer-order tokens, including trivia and the terminal EOF sentinel.
    tokens: Vec<Token>,
    /// Source text for physical-line checks, absent for token-only constructors.
    source: String,
    /// Start of the innermost statement.
    statement_start: Option<Span>,
    /// Raw token index; grammar peeks can see past trivia without moving this position.
    pos: usize,
    /// Ascending indices of non-trivia tokens in `tokens`, including EOF.
    ///
    /// Built once so `peek_at` uses indexed lookahead instead of repeatedly walking trivia.
    /// A synchronized cursor gives constant-time lookup; a stale cursor costs a binary search.
    non_trivia_indices: Vec<usize>,
    /// Cached first non-trivia index at or beyond `pos`.
    ///
    /// `restore` resynchronizes it; `peek_at` falls back to binary search if it is stale.
    non_trivia_cursor: usize,
    /// Buffered diagnostics; speculative rollback truncates only entries added since its mark.
    errors: Vec<ParseError>,
    /// Next syntax-local node ID; speculative allocations can be reused after rollback.
    next_node_id: NodeId,
    /// Symbol owner for tokens and generated syntax; moved to the result after parsing.
    interner: Interner,
    /// `⊺` postfix method marker, interned once at construction so
    /// `parse_transpose_postfix` does no per-occurrence interning. The
    /// canonical intrinsic spellings are interned alongside it for the
    /// semantic marker rewrite but only this handle is read back.
    transpose_marker_glyph_method: Symbol,
    /// `ⅈ` postfix method marker, interned once at construction so
    /// `parse_imaginary_postfix` does no per-occurrence interning.
    imaginary_marker_glyph_method: Symbol,
    /// Declaration admission policy supplied by the frontend.
    options: ParseOptions,
    /// Whether undeclared source spellings may claim canonical registry keywords.
    keyword_surface: KeywordSurfaceMode,
    /// English-only retired-syntax hints (`await_const`, `async_generator`, etc.).
    english_retired_syntax_hints: bool,
    /// Authored keyword spelling to canonical Latin identity.
    reader_keyword_latin_keys: HashMap<String, String>,
    /// Canonical keyword identity to preferred diagnostic spelling.
    reader_keyword_surfaces: HashMap<String, String>,
    /// Authored type spelling to canonical Latin type identity.
    reader_type_latin_keys: HashMap<String, String>,
    /// Canonical type identity to preferred diagnostic spelling.
    reader_type_surfaces: HashMap<String, String>,
    /// Encountered deprecated keyword spellings for parser-side deprecation diagnostics.
    reader_deprecated_keywords: HashMap<String, DeprecatedSpellingEntry>,
    /// Encountered deprecated type spellings for parser-side deprecation diagnostics.
    reader_deprecated_types: HashMap<String, DeprecatedSpellingEntry>,
    /// Deprecated keyword/type spelling uses claimed by committed grammar rules.
    deprecated_spellings: Vec<DeprecatedSpellingUse>,
    /// Spans of `@ radix` annotation root names encountered during committed parsing.
    deprecated_radix_annotations: Vec<Span>,
    /// Non-fatal syntax advisories recorded during committed parsing.
    syntax_deprecations: Vec<ParseError>,
    /// Committed authored `↠` and `↞` token spans.
    shaped_operator_spans: Vec<Span>,
    /// Whether the reader pack explicitly admits canonical Latin type spellings.
    has_latin_fallback: bool,
    /// Reader spelling to canonical key of each math prefix word (`sin x`).
    ///
    /// Registry-direct Latin by default; [`parse_with_options`] installs the
    /// lexer's pack spellings. Consulted only in a unary operand slot.
    reader_math_prefix_keys: HashMap<String, &'static str>,
    /// Authored spellings for radix-prefixed or underscore-separated `Integer` tokens by `(start, end)`.
    authored_int_spellings: HashMap<(u32, u32), Symbol>,
    /// Source spellings found after type-declaration introducers in the token pre-scan.
    ///
    /// `casu` type-name lookahead is order-independent, including declarations later in the
    /// file. This set is not a scope or resolver table: the scan can also capture annotation
    /// type-parameter names and does not validate declarations.
    declared_type_names: HashSet<String>,
    /// Whether direct slots of the current tensor shape tuple may contain length ranges.
    tensor_shape_range_context: bool,
    /// Projection atoms are admitted only under extent brackets.
    bracketed_shape_context: bool,
    /// Local member or alias spellings found in selective imports, used as type candidates.
    ///
    /// Named/wildcard imports do not contribute their namespace bindings. The pre-scan reads
    /// tokens only, never imported files, so semantic analysis must still determine what each
    /// candidate names and whether it belongs to the scrutinee's closed set.
    imported_type_names: HashSet<String>,
    /// Grammar nesting levels currently open, bounded by [`MAX_PARSE_DEPTH`].
    ///
    /// Raised and lowered around each recursive entry point, so a rejected
    /// subtree leaves the count as it found it.
    nesting_depth: u32,
    /// Whether parsing is inside a test case body.
    in_test_body: bool,
    /// Fold and postfix-lookahead charges against the current expression root.
    ///
    /// Reset when an expression root opens, bounded by [`MAX_PARSE_OPERATORS`].
    folded_operators: usize,
    /// Number of `parse_expression` contexts currently open.
    ///
    /// A count of zero marks the next `parse_expression` call as a new root.
    expression_contexts: u32,
    /// Whether postfix `↦` participates in the current expression precedence tier.
    /// Range-bound and construction-source entries suppress it until their nested
    /// `parse_expression` calls begin a new expression context.
    conversion_postfix_enabled: bool,
    /// Nesting depth of bodies where statement-final `siste` is contextual.
    carried_body_depth: u32,
    /// Expression-context depth at which a sort or reduction expression may not
    /// claim a `sit`/`varia` binder, lockstep join, or empty-brace constructor.
    ///
    /// Set while an `itera` source parses: the enclosing loop owns lockstep `cum`
    /// joins, the loop's own `sit`/`varia` binder, and an empty `{}` body. A
    /// parenthesized source opens a deeper context and stays unrestricted.
    /// `None` leaves recognition unrestricted by this context guard.
    sort_body_barred_at: Option<u32>,
    /// Expression-context depth at which a trailing same-line `via <ident>`
    /// belongs to an enclosing conversion assignment (`↤` / `↞`) or conversion
    /// target (`↦`), rather than being a disallowed trailing policy on a call.
    conversion_rhs_allows_via_at: Option<u32>,
    /// Expression-context depth at which `Ident { ... }` / `path { ... }` may
    /// not claim `{` as a typed construction literal because `{` introduces the
    /// enclosing statement's body block (`if`, `while`, `for`, `switch`, `guard`).
    /// Parenthesized expressions open a deeper context and stay unrestricted.
    block_brace_barred_at: Option<u32>,
    /// Expression-context depth at which a newline-prefixed `space` member
    /// introducer (`axis`, `cum`/`with`, `sine`/`without`, `functio`/`fn`) ends
    /// the enclosing space member expression instead of parsing as an operand.
    space_member_expr_at: Option<u32>,
    /// Set while the annotated top-level `functio` or genus method that follows
    /// a `@ nondum` annotation is about to parse, so its signature may omit the
    /// body.
    ///
    /// Consumed (cleared) by the function or kernel declaration parser on entry,
    /// so it never reaches a nested declaration.
    nondum_function_pending: bool,
    /// Set while a statement parses under a non-empty stack of authored
    /// annotations (`parse_annotated_stmt` path): a kernel declaration head
    /// claimed there is not bare, so its claim folds no synthetic boundary
    /// newline into the statement trivia (the authored annotation line's own
    /// terminator already rides the run, exactly as the annotation form's
    /// combining attaches it).
    ///
    /// Read and cleared by the kernel-head dispatch, so a nested statement
    /// never inherits an outer stack.
    head_under_authored_annotations: bool,
    /// Monotonic counter for synthetic internal function names generated by
    /// top-level `answer '<route>' (...)` declaration heads.
    next_answer_decl_ordinal: u32,
    /// Set once either budget is exhausted; parsing then stops descending.
    ///
    /// A budget diagnostic is raised where the budget was spent, which can be a
    /// position the statement loops would otherwise re-enter and fail on again
    /// without consuming a token. Stopping the enclosing statement/program
    /// loops prevents repeated attempts to descend into the rejected remainder.
    budget_exhausted: bool,
    /// The diagnostic that spent the budget; `None` before the first exhaustion.
    ///
    /// Kept so every later refusal reports the construct that actually crossed
    /// the budget: a speculative sub-parse may discard the crossing error and
    /// continue, and a synthetic "budget spent" report would hide the cause.
    budget_diagnostic: Option<ParseError>,
    /// Value conditionals built so far, as `(node id, span)` in build order.
    ///
    /// IDs increase in committed construction order, so a conditional whose ID is at least
    /// the saved counter at the start of another conditional's condition was built inside it.
    /// The conditional parser uses this to reject nested conditionals. `restore` drops
    /// entries built by a discarded speculative parse.
    conditionals: Vec<(NodeId, Span)>,
    #[cfg(test)]
    conditional_lookup_inspections: usize,
    /// Expression depth at which a call-shaped conditional keyword is being
    /// tried as a call. Arguments and groups enter deeper expression contexts;
    /// the statement's body parses after this preference has been restored.
    conditional_calls_preferred_at: Option<u32>,
    /// A value binding or parameter named `nihil` has been parsed. The bare
    /// `nihil` retired-null spelling (`PARSE030`) is then an ordinary read of
    /// that binding: keywords are contextual and a binding may shadow them.
    /// Monotone over the file; `nihil` in an earlier, unrelated scope is not
    /// distinguished from the declared name.
    null_type_value_bindings: HashSet<String>,
    /// Nesting depth inside parenthesized expressions `(...)`, where newlines
    /// continue an expression rather than opening a new statement.
    paren_expr_depth: u32,
    #[cfg(test)]
    test_deprecation_override: Option<radix_diagnostics::DeprecationSpec>,
}

/// Frontend admission policy for function declarations; not semantic validation.
///
/// The default disables general signature-only declarations. Authored `nondum` annotations
/// provide a separate bodyless-declaration path even when this policy is disabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParseOptions {
    /// Allow a function declaration to omit its block without an authored `nondum` annotation.
    ///
    /// Intended for library/interface analysis. The shared function-declaration parser also
    /// serves methods and kernel heads; this flag is not restricted to top-level functions.
    /// An omitted block is stored as `FuncDecl::body == None`, not synthesized as an empty body.
    /// `false` requires a block unless the declaration has the separate annotation exemption.
    pub allow_bodyless_functions: bool,

    /// Active Faber language edition for edition-gated syntax recognition.
    pub edition: radix_diagnostics::Edition,
}

/// Consume lexer output with the default declaration policy.
///
/// Equivalent to [`parse_with_options`] with `ParseOptions::default()`. Reader identities from
/// the lexer are preserved; this is not implicitly a Latin-only entry point. Source preparation
/// and frontmatter removal must already have happened before lexing.
///
/// # Errors
///
/// Errors are carried in [`ParseResult::errors`], not a Rust `Result`. Lexical errors prevent
/// parsing and yield no program; syntax errors can accompany a recovered program. See
/// [`parse_with_options`] for the full input and diagnostic contract.
///
/// # Panics
///
/// The same trusted token/interner invariants as [`parse_with_options`] apply; a manually
/// assembled, inconsistent lexer result can panic during parsing.
#[must_use]
pub fn parse(lex_result: LexResult) -> ParseResult {
    parse_with_options(lex_result, ParseOptions::default())
}

/// Consume lexer output and produce untyped syntax under explicit declaration policy.
///
/// Supply an intact [`LexResult`] from the lexer: its nonempty token stream must end in EOF,
/// all token symbols must belong to its interner, and reader identity/spelling maps must describe
/// that same run. These invariants are trusted rather than revalidated. The parser extends and
/// returns the interner; it does not perform I/O or render diagnostic prose.
///
/// Non-fatal locale suggestions and mixed-script advisories are not copied into [`ParseResult`].
/// A caller needing them must retain or report them before consuming the lexer result, as the
/// module driver does.
///
/// # Errors
///
/// Any lexer errors return `program: None`, preserving each lexical kind, span, and named fact
/// as a [`ParseError`]. Otherwise parsing returns `Some(Program)`, possibly partial, alongside
/// syntax, comment-placement, or resource-budget diagnostics. Recovery does not make that tree
/// valid for emission; use [`ParseResult::success`] and retain errors through later analysis.
///
/// # Panics
///
/// A manually assembled lexer result that violates the token or symbol invariants can panic
/// through indexing or symbol resolution. This API does not validate arbitrary token streams.
#[must_use]
pub fn parse_with_options(lex_result: LexResult, options: ParseOptions) -> ParseResult {
    let LexResult {
        tokens,
        source,
        errors,
        reader_keyword_latin_keys,
        reader_keyword_surfaces,
        reader_type_latin_keys,
        reader_type_surfaces,
        reader_deprecated_keywords,
        reader_deprecated_types,
        reader_math_prefix_keys,
        has_latin_fallback,
        keyword_surface,
        reader_pack_id,
        authored_int_spellings,
        interner,
        ..
    } = lex_result;
    if !errors.is_empty() {
        return ParseResult {
            program: None,
            errors: lex_errors_to_parse_errors(errors),
            interner,
            deprecated_spellings: Vec::new(),
            deprecated_radix_annotations: Vec::new(),
            syntax_deprecations: Vec::new(),
        };
    }

    let mut parser = Parser::new_with_reader_identities_and_fallback(
        tokens,
        interner,
        options,
        reader_keyword_latin_keys,
        reader_keyword_surfaces,
        reader_type_latin_keys,
        reader_type_surfaces,
        keyword_surface,
        has_latin_fallback,
    );
    parser.source = source;
    parser.reader_deprecated_keywords = reader_deprecated_keywords;
    parser.reader_deprecated_types = reader_deprecated_types;
    parser.english_retired_syntax_hints = reader_pack_id.as_deref() == Some("en");
    parser.reader_math_prefix_keys = reader_math_prefix_keys;
    parser.authored_int_spellings = authored_int_spellings;
    parser.parse_program()
}

/// Bridge lexical failures without replacing their typed kind or named diagnostic facts.
///
/// Conversion preserves input order; the parser category is `LexError` while `error_kind`
/// retains the upstream lexical classification for the diagnostic renderer.
fn lex_errors_to_parse_errors(errors: Vec<radix_lexer::LexError>) -> Vec<ParseError> {
    errors
        .into_iter()
        .map(|error| {
            let kind = error.kind;
            let mut parse_error = ParseError::structured(ParseErrorKind::LexError, error.span);
            parse_error.error_kind = Some(PhaseErrorKind::Lex(kind));
            parse_error.diagnostic_id = error.diagnostic_id;
            parse_error.args.extend(error.args);
            parse_error
        })
        .collect()
}

impl Parser {
    /// Create a registry-direct parser from tokens and their matching interner.
    ///
    /// `tokens` must be nonempty, ordered as in the source, and terminated by EOF; every symbol
    /// must resolve in `interner`. This constructor does not check those invariants or carry
    /// lexer diagnostics. It interns parser-owned marker names and scans declaration/import
    /// candidates without resolving imports or performing I/O.
    ///
    /// Reader identity and spelling maps are empty here, with no explicit Latin type fallback.
    /// Use [`parse_with_options`] instead when the lexer used a reader pack; extracting only
    /// its tokens and interner would lose the pack's contextual keyword/type claims.
    ///
    /// # Panics
    ///
    /// Symbol resolution during the pre-scans can panic if the interner does not own the token
    /// symbols. Other malformed-stream failures can arise later in [`Parser::parse_program`].
    #[must_use]
    pub fn new(tokens: Vec<Token>, interner: Interner, options: ParseOptions) -> Self {
        Self::new_with_reader_identities(
            tokens,
            interner,
            options,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            KeywordSurfaceMode::RegistryDirect,
        )
    }

    /// Construct with explicit reader maps and no canonical Latin type fallback.
    ///
    /// The maps must accompany these tokens; an empty map is meaningful under registry-direct
    /// policy, not permission to infer a missing reader pack.
    #[allow(clippy::too_many_arguments)]
    fn new_with_reader_identities(
        tokens: Vec<Token>,
        interner: Interner,
        options: ParseOptions,
        reader_keyword_latin_keys: HashMap<String, String>,
        reader_keyword_surfaces: HashMap<String, String>,
        reader_type_latin_keys: HashMap<String, String>,
        reader_type_surfaces: HashMap<String, String>,
        keyword_surface: KeywordSurfaceMode,
    ) -> Self {
        Self::new_with_reader_identities_and_fallback(
            tokens,
            interner,
            options,
            reader_keyword_latin_keys,
            reader_keyword_surfaces,
            reader_type_latin_keys,
            reader_type_surfaces,
            keyword_surface,
            false,
        )
    }

    /// Initialize shared grammar state, marker symbols, and order-independent name candidates.
    ///
    /// Keyword/type maps go from source spelling to Latin identity; the reverse maps supply
    /// diagnostic spellings. `has_latin_fallback` applies to type-word rejection, independently
    /// of the keyword surface gate. No companion map is recomputed from tokens here.
    #[allow(clippy::too_many_arguments)]
    fn new_with_reader_identities_and_fallback(
        tokens: Vec<Token>,
        interner: Interner,
        options: ParseOptions,
        reader_keyword_latin_keys: HashMap<String, String>,
        reader_keyword_surfaces: HashMap<String, String>,
        reader_type_latin_keys: HashMap<String, String>,
        reader_type_surfaces: HashMap<String, String>,
        keyword_surface: KeywordSurfaceMode,
        has_latin_fallback: bool,
    ) -> Self {
        let non_trivia_indices: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, tok)| (!tok.kind.is_trivia()).then_some(i))
            .collect();
        let mut interner = interner;
        // The glyph marker names the parsed Ident; the canonical intrinsic
        // spelling exists for the semantic rewrite and is never read back.
        interner.intern("transpose");
        let transpose_marker_glyph_method = interner.intern(expr::GLYPH_TRANSPOSE_METHOD);
        let imaginary_marker_glyph_method = interner.intern(expr::GLYPH_IMAGINARY_METHOD);
        let mut parser = Self {
            tokens,
            source: String::new(),
            statement_start: None,
            pos: 0,
            non_trivia_indices,
            non_trivia_cursor: 0,
            errors: Vec::new(),
            next_node_id: 0,
            interner,
            transpose_marker_glyph_method,
            imaginary_marker_glyph_method,
            options,
            keyword_surface,
            english_retired_syntax_hints: false,
            reader_keyword_latin_keys,
            reader_keyword_surfaces,
            reader_type_latin_keys,
            reader_type_surfaces,
            reader_deprecated_keywords: HashMap::new(),
            reader_deprecated_types: HashMap::new(),
            deprecated_spellings: Vec::new(),
            deprecated_radix_annotations: Vec::new(),
            syntax_deprecations: Vec::new(),
            shaped_operator_spans: Vec::new(),
            has_latin_fallback,
            reader_math_prefix_keys: radix_lexer::MATH_PREFIX_KEYS
                .iter()
                .map(|key| ((*key).to_owned(), *key))
                .collect(),
            authored_int_spellings: HashMap::new(),
            declared_type_names: HashSet::new(),
            tensor_shape_range_context: false,
            bracketed_shape_context: false,
            imported_type_names: HashSet::new(),
            nesting_depth: 0,
            in_test_body: false,
            folded_operators: 0,
            expression_contexts: 0,
            carried_body_depth: 0,
            conversion_postfix_enabled: true,
            sort_body_barred_at: None,
            conversion_rhs_allows_via_at: None,
            block_brace_barred_at: None,
            space_member_expr_at: None,
            nondum_function_pending: false,
            head_under_authored_annotations: false,
            next_answer_decl_ordinal: 0,
            budget_exhausted: false,
            budget_diagnostic: None,
            conditionals: Vec::new(),
            #[cfg(test)]
            conditional_lookup_inspections: 0,
            conditional_calls_preferred_at: None,
            null_type_value_bindings: HashSet::new(),
            paren_expr_depth: 0,
            #[cfg(test)]
            test_deprecation_override: None,
        };
        parser.declared_type_names = parser.scan_declared_type_names();
        parser.imported_type_names = parser.scan_imported_type_names();
        parser
    }

    /// Collect type-name candidates without depending on declaration order.
    ///
    /// The scan recognizes dedicated kinds and pack-aware identifier claims for `genus`,
    /// `implendum`, `ordo`, `discretio`, and `typus`, then records the following identifier.
    /// It ignores scope and validity, so annotation-position `typus` rows can contribute
    /// parameter names too. Only pattern lookahead uses this candidate set; `est` parses a
    /// type unconditionally rather than consulting it.
    fn scan_declared_type_names(&self) -> HashSet<String> {
        let mut names = HashSet::new();
        let mut expect_name = false;
        for token in &self.tokens {
            if token.kind.is_trivia() {
                continue;
            }
            if expect_name {
                if let TokenKind::Ident(sym) = token.kind {
                    names.insert(self.interner.resolve(sym).to_owned());
                }
                expect_name = false;
                continue;
            }
            let introduces_type_decl = match token.kind {
                TokenKind::Genus
                | TokenKind::Implendum
                | TokenKind::Ordo
                | TokenKind::Discretio
                | TokenKind::Typus => true,
                TokenKind::Ident(sym) => {
                    let identity = self
                        .keyword_claim_key(sym)
                        .and_then(lookup_keyword_spec)
                        .and_then(|spec| spec.token_kind.clone());
                    matches!(
                        identity,
                        Some(
                            TokenKind::Genus
                                | TokenKind::Implendum
                                | TokenKind::Ordo
                                | TokenKind::Discretio
                                | TokenKind::Typus
                        )
                    )
                }
                _ => false,
            };
            if introduces_type_decl {
                expect_name = true;
            }
        }
        names
    }

    /// Collect selective-import member names, substituting local aliases where present.
    ///
    /// This token-only scan uses the same selective-list lookahead as import parsing, including
    /// the distinction between `fixum` as a list introducer and a following declaration. Record
    /// imports (`importa { ... }`) have no selective list and contribute nothing. The result
    /// supplies pattern candidates, not proof that any imported member is actually a type.
    fn scan_imported_type_names(&self) -> HashSet<String> {
        let tokens: Vec<&radix_lexer::Token> = self
            .tokens
            .iter()
            .filter(|token| !token.kind.is_trivia())
            .collect();
        let keyword_at = |index: usize, identity: TokenKind| -> bool {
            tokens
                .get(index)
                .is_some_and(|token| self.token_keyword_identity(&token.kind) == Some(identity))
        };
        let mut names = HashSet::new();
        let mut index = 0;
        while index < tokens.len() {
            if !keyword_at(index, TokenKind::Importa) {
                index += 1;
                continue;
            }
            index += 1;
            if keyword_at(index, TokenKind::LBrace) || !keyword_at(index, TokenKind::Ex) {
                continue;
            }
            index += 1;
            if !matches!(
                tokens.get(index).map(|token| &token.kind),
                Some(TokenKind::String(_))
            ) {
                continue;
            }
            index += 1;
            if keyword_at(index, TokenKind::Publica) {
                index += 1;
            }
            if !keyword_at(index, TokenKind::Fixum)
                || !self.const_opens_selective_list(&tokens, index + 1)
            {
                continue;
            }
            index += 1;
            // Members: `name [ut alias]` separated by commas; a name that
            // cannot start a member after a comma is a trailing comma.
            while let Some((name, next)) = self.import_member_name(&tokens, index) {
                let mut cursor = next;
                if keyword_at(cursor, TokenKind::Ut) {
                    let Some((alias, alias_next)) = self.import_member_name(&tokens, cursor + 1)
                    else {
                        break;
                    };
                    names.insert(alias);
                    cursor = alias_next;
                } else {
                    names.insert(name);
                }
                if !keyword_at(cursor, TokenKind::Comma) {
                    break;
                }
                index = cursor + 1;
                if !self.import_member_starts_here(&tokens, index) {
                    break;
                }
            }
        }
        names
    }

    /// Resolve the import-relevant token kinds or a contextual identifier's keyword identity.
    ///
    /// Dedicated punctuation/keyword kinds outside the import scan's subset return `None`;
    /// identifier claims use the registry and can return other keyword identities as lookahead.
    fn token_keyword_identity(&self, kind: &TokenKind) -> Option<TokenKind> {
        match kind {
            TokenKind::Importa
            | TokenKind::Ex
            | TokenKind::Publica
            | TokenKind::Fixum
            | TokenKind::Ut
            | TokenKind::LBrace
            | TokenKind::Comma => Some(kind.clone()),
            TokenKind::Ident(sym) => self
                .keyword_claim_key(*sym)
                .and_then(lookup_keyword_spec)
                .and_then(|spec| spec.token_kind.clone()),
            _ => None,
        }
    }

    /// Token-index counterpart of `import_const_starts_selective_list`.
    ///
    /// `index` is just after `fixum`, in a trivia-free token view. Ambiguous name-like forms
    /// are classified using the next token so the scan does not steal a following declaration.
    fn const_opens_selective_list(&self, tokens: &[&radix_lexer::Token], index: usize) -> bool {
        let Some(kind) = tokens.get(index).map(|token| &token.kind) else {
            return true;
        };
        match kind {
            TokenKind::Eof | TokenKind::Comma | TokenKind::Star => true,
            kind if self.token_keyword_identity(kind) == Some(TokenKind::Ut) => true,
            kind if Self::is_import_binding_name_kind(kind) => {
                match tokens.get(index + 1).map(|token| &token.kind) {
                    None | Some(TokenKind::Eof | TokenKind::Comma | TokenKind::Star) => true,
                    Some(kind) if self.token_keyword_identity(kind) == Some(TokenKind::Ut) => true,
                    Some(kind) if matches!(kind, TokenKind::Ident(_)) => {
                        self.token_keyword_identity(kind).is_some()
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Token-kind counterpart of `is_import_binding_name`, without advancing the parser.
    fn is_import_binding_name_kind(kind: &TokenKind) -> bool {
        match kind {
            TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::Tag => true,
            kind => keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind).is_some(),
        }
    }

    /// The member (or alias) name at `index`, with the index just past it.
    ///
    /// Accepts identifier/underscore tokens, retaining their surface spelling. Keyword-spelled
    /// identifiers need the declaration-name owner exemption; `ut` is always excluded as the
    /// alias marker. Returns `None` at a missing or inadmissible name token. This scan only
    /// collects candidate names and does not check duplicate imports or resolve their targets.
    fn import_member_name(
        &self,
        tokens: &[&radix_lexer::Token],
        index: usize,
    ) -> Option<(String, usize)> {
        let kind = &tokens.get(index)?.kind;
        if self.token_keyword_identity(kind) == Some(TokenKind::Ut) {
            return None;
        }
        match kind {
            TokenKind::Ident(sym) => {
                if let Some(identity) = self.token_keyword_identity(kind)
                    && keyword_allowed_as_ident(KeywordOwner::DeclarationName, &identity).is_none()
                {
                    return None;
                }
                Some((self.interner.resolve(*sym).to_owned(), index + 1))
            }
            TokenKind::Underscore(sym) => Some((self.interner.resolve(*sym).to_owned(), index + 1)),
            _ => None,
        }
    }

    /// Token-index counterpart of `import_value_member_starts_here`.
    ///
    /// Keyword claims stop the member scan; `Star` remains a possible member start so normal
    /// import parsing can diagnose or consume its own special shape.
    fn import_member_starts_here(&self, tokens: &[&radix_lexer::Token], index: usize) -> bool {
        match tokens.get(index).map(|token| &token.kind) {
            Some(TokenKind::Ident(sym)) => self
                .keyword_claim_key(*sym)
                .and_then(lookup_keyword_spec)
                .is_none(),
            Some(TokenKind::Underscore(_) | TokenKind::Star) => true,
            _ => false,
        }
    }

    /// Parse the complete remaining source body and transfer its diagnostics and symbol table.
    ///
    /// The caller must supply the token/interner invariants of [`Parser::new`] and arrange any
    /// frontmatter removal before lexing. This entry point recognizes an optional initial
    /// `regio` declaration, then statements. Empty input produces an empty program. Comments
    /// before EOF are retained on the program end, and a final ownership check diagnoses
    /// comments not carried by syntax unless a resource budget stopped parsing early.
    ///
    /// This always returns `program: Some(...)`, even on recovery or budget exhaustion. Failed
    /// statements can be omitted and retained statements can contain recovered substructure;
    /// no resolution, typing, or backend eligibility is established. Only this parser's
    /// in-memory state changes: no diagnostics are printed and no external resources are read.
    ///
    /// # Errors
    ///
    /// Syntax errors, misplaced/duplicate module declarations, comment-placement errors, and
    /// exhausted budgets are accumulated in [`ParseResult::errors`]. Ordinary statement errors
    /// recover at restart boundaries; budget exhaustion ends the enclosing parse loops.
    ///
    /// # Panics
    ///
    /// Invalid token-stream or symbol ownership invariants can panic through indexing or
    /// interner resolution. This method drains the parser's interner and error buffer into the
    /// result; discard the parser afterward. Reusing it with the old token symbols is invalid.
    pub fn parse_program(&mut self) -> ParseResult {
        let start = self.current_span();
        let mut stmts = Vec::new();
        let region = self.try_parse_region_decl();

        while !self.is_at_end() && !self.budget_exhausted {
            if self.reject_misplaced_region_decl(region.is_some()) {
                continue;
            }
            match self.parse_stmt() {
                Ok(stmt) => stmts.push(stmt),
                Err(e) => {
                    self.errors.push(e);
                    self.synchronize(false);
                }
            }
        }

        // Trailing trivia (after the last declaration) has no following
        // statement; retain it on the program-end boundary so the post-parse
        // completeness check can claim it instead of discarding it.
        let end_trivia = self.parse_block_end_trivia();
        let end = self.previous_span();
        let span = start.merge(end);

        let program = Program {
            shaped_operator_spans: std::mem::take(&mut self.shaped_operator_spans),
            statements: stmts,
            span,
            end_trivia,
            region,
        };

        // Claimed-comment accounting: every `LineComment` token is either
        // present in a legal syntax trivia carrier or reported here. A spent
        // parse budget leaves the rest of the source unparsed, so comment
        // placement there is not a finding: the budget diagnostic is the report.
        if !self.budget_exhausted {
            claim::check(self, &program);
        }

        ParseResult {
            program: Some(program),
            errors: std::mem::take(&mut self.errors),
            interner: std::mem::take(&mut self.interner),
            deprecated_spellings: std::mem::take(&mut self.deprecated_spellings),
            deprecated_radix_annotations: std::mem::take(&mut self.deprecated_radix_annotations),
            syntax_deprecations: std::mem::take(&mut self.syntax_deprecations),
        }
    }

    // FILE NAME DECLARATION

    /// The declared name when the current top-level word starts `regio NAME`.
    ///
    /// `regio` (English `module`) is contextual: this helper recognizes it only when a name
    /// follows. Top-level callers decide placement; the spelling remains an ordinary
    /// identifier outside that declaration shape.
    fn region_decl_name(&self) -> Option<radix_lexer::Symbol> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return None;
        };
        if self.keyword_claim_id(sym) != Some(KeywordId::Regio) {
            return None;
        }
        match self.peek_at(1).kind {
            TokenKind::Ident(name) => Some(name),
            _ => None,
        }
    }

    /// Parse `regio NAME` with its leading trivia, or rewind when absent.
    ///
    /// Leading comments stay with the first statement when the file has no
    /// `regio` declaration, so the checkpoint rewinds past them. The
    /// misplaced-declaration check reads the same shape speculatively.
    fn try_parse_region_decl(&mut self) -> Option<RegionDecl> {
        let checkpoint = self.checkpoint();
        let leading_trivia = self.parse_leading_trivia();
        let annotations = if self.check(&TokenKind::At) {
            match self.parse_annotations() {
                Ok(annots) => annots,
                Err(_) => {
                    self.restore(checkpoint);
                    return None;
                }
            }
        } else {
            Vec::new()
        };
        let Some(name) = self.region_decl_name() else {
            self.restore(checkpoint);
            return None;
        };
        Some(self.parse_region_decl(leading_trivia, annotations, name))
    }

    /// Consume a module declaration already recognized by `region_decl_name`.
    ///
    /// `name` must be the lookahead identifier; supplied trivia becomes declaration-owned.
    fn parse_region_decl(
        &mut self,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<radix_syntax::Annotation>,
        name: radix_lexer::Symbol,
    ) -> RegionDecl {
        let start = self.current_span();
        self.advance();
        self.advance_non_keyword();
        let name_span = self.previous_span();
        RegionDecl {
            name: Ident {
                name,
                span: name_span,
            },
            annotations,
            span: start.merge(name_span),
            leading_trivia,
        }
    }

    /// Report a `regio` declaration that is not the file's first declaration.
    ///
    /// Returns whether one was consumed. A second declaration is a duplicate;
    /// one after any import or declaration is misplaced.
    fn reject_misplaced_region_decl(&mut self, has_region: bool) -> bool {
        let Some(decl) = self.try_parse_region_decl() else {
            return false;
        };
        let id = if has_region {
            DiagnosticId::ModuleDeclarationDuplicate
        } else {
            DiagnosticId::ModuleDeclarationMisplaced
        };
        self.errors.push(
            ParseError::from_id(id, ParseErrorKind::DeclarationInvalid, decl.span)
                .with_arg("name", self.interner.resolve(decl.name.name).to_owned()),
        );
        true
    }

    // TOKEN NAVIGATION
    //
    // Comments and newlines are syntactically insignificant in expressions, so
    // these helpers skip trivia before grammar code sees a current token.

    /// Allocate a fresh node ID for `AST` construction.
    ///
    /// Later compiler phases use node IDs to attach semantic facts to syntax.
    /// Allocation is parse-order-local, so callers must not persist these IDs as
    /// cross-run source identity.
    fn next_id(&mut self) -> NodeId {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    /// Save raw position, the next syntax ID, and diagnostic length for local rollback.
    ///
    /// This is not a full state snapshot: interning, resource charges, and context flags are
    /// not saved. A speculative caller must manage any context changes it introduces.
    fn checkpoint(&self) -> Checkpoint {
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
    fn restore(&mut self, checkpoint: Checkpoint) {
        self.pos = checkpoint.0;
        self.next_node_id = checkpoint.1;
        self.errors.truncate(checkpoint.2);
        self.deprecated_spellings.truncate(checkpoint.3);
        self.deprecated_radix_annotations.truncate(checkpoint.4);
        self.syntax_deprecations.truncate(checkpoint.5);
        self.shaped_operator_spans.truncate(checkpoint.6);
        self.conditionals.retain(|&(id, _)| id < checkpoint.1);
        // pos may have moved backward; re-sync the non-trivia cursor.
        self.sync_non_trivia_cursor();
    }

    /// Run `parse` as a speculative alternative and keep its `Some` result.
    ///
    /// An `Err` or `None` discards the attempt: the cursor, node IDs, diagnostics,
    /// and conditional entries roll back through [`restore`](Self::restore).
    /// Discarded work also refunds its resource charges and persistent grammar
    /// state. Scoped context flags are restored by the subparsers that set them.
    fn speculate<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<Option<T>, ParseError>,
    ) -> Option<T> {
        let saved = self.speculation_mark();
        match parse(self) {
            Ok(Some(value)) => Some(value),
            Ok(None) | Err(_) => {
                self.discard(saved);
                None
            }
        }
    }

    fn speculation_mark(&self) -> SpeculationMark {
        SpeculationMark {
            checkpoint: self.checkpoint(),
            folded_operators: self.folded_operators,
            budget_exhausted: self.budget_exhausted,
            budget_diagnostic: self.budget_diagnostic.clone(),
            null_type_value_bindings: self.null_type_value_bindings.clone(),
            paren_expr_depth: self.paren_expr_depth,
            bodyless_function_pending: self.nondum_function_pending,
            head_under_authored_annotations: self.head_under_authored_annotations,
        }
    }

    fn discard(&mut self, saved: SpeculationMark) {
        self.restore(saved.checkpoint);
        self.folded_operators = saved.folded_operators;
        self.budget_exhausted = saved.budget_exhausted;
        self.budget_diagnostic = saved.budget_diagnostic;
        self.null_type_value_bindings = saved.null_type_value_bindings;
        self.paren_expr_depth = saved.paren_expr_depth;
        self.nondum_function_pending = saved.bodyless_function_pending;
        self.head_under_authored_annotations = saved.head_under_authored_annotations;
    }

    /// Align `non_trivia_cursor` to the first non-trivia index ≽ `pos`.
    fn sync_non_trivia_cursor(&mut self) {
        self.non_trivia_cursor = self.non_trivia_indices.partition_point(|&i| i < self.pos);
    }

    // RESOURCE BUDGETS
    //
    // Both budgets fail closed with a parse diagnostic: the rejected subtree
    // travels the ordinary error path (statement recovery), so deep or long
    // input becomes a reportable diagnostic instead of a stack abort.

    /// Run `parse` one grammar nesting level deeper, failing closed past
    /// [`MAX_PARSE_DEPTH`].
    ///
    /// The level is released on every exit, including the failing one, so a
    /// rejected subtree never leaves the count inflated for its siblings. The
    /// first failure stops the enclosing statement loops (`budget_exhausted`), and later calls
    /// return the stored cause instead of repeatedly attempting the rejected subtree.
    fn nested<T>(
        &mut self,
        kind: ParseErrorKind,
        span: Span,
        parse: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.budget_exhausted {
            return Err(self.spent_budget_error(kind, span));
        }
        self.nesting_depth = self.nesting_depth.saturating_add(1);
        let result = if self.nesting_depth > MAX_PARSE_DEPTH {
            Err(self.spend_budget(Self::nesting_too_deep_error(kind, span)))
        } else {
            parse(self)
        };
        self.nesting_depth = self.nesting_depth.saturating_sub(1);
        result
    }

    /// Charge one binary/type-test fold or postfix-lookahead step to the expression root,
    /// failing closed past [`MAX_PARSE_OPERATORS`].
    ///
    /// Charging loop-built shapes keeps them bounded even when parser recursion is shallow.
    /// The counter includes nested expression contexts; only a discarded `speculate`
    /// alternative refunds its charges.
    fn charge_fold(&mut self, span: Span) -> Result<(), ParseError> {
        if self.budget_exhausted {
            return Err(self.spent_budget_error(ParseErrorKind::ExpressionInvalid, span));
        }
        self.folded_operators = self.folded_operators.saturating_add(1);
        if self.folded_operators > MAX_PARSE_OPERATORS {
            let error = ParseError::from_id(
                DiagnosticId::ExpressionTooLong,
                ParseErrorKind::ExpressionInvalid,
                span,
            )
            .with_arg("limit", MAX_PARSE_OPERATORS.to_string());
            return Err(self.spend_budget(error));
        }
        Ok(())
    }

    /// Mark the budget spent and hand back the diagnostic that spent it.
    fn spend_budget(&mut self, error: ParseError) -> ParseError {
        self.budget_exhausted = true;
        self.budget_diagnostic = Some(error.clone());
        error
    }

    /// Diagnostic for any construct reached after a budget was already spent.
    fn spent_budget_error(&self, kind: ParseErrorKind, span: Span) -> ParseError {
        self.budget_diagnostic
            .clone()
            .unwrap_or_else(|| Self::nesting_too_deep_error(kind, span))
    }

    /// Diagnostic for source nesting past [`MAX_PARSE_DEPTH`].
    ///
    /// `kind` is the grammar area the nesting was found in, so the report keeps
    /// the expression/type/statement classification the catalog already uses.
    fn nesting_too_deep_error(kind: ParseErrorKind, span: Span) -> ParseError {
        let id = match kind {
            ParseErrorKind::StatementInvalid => DiagnosticId::ParseNestingTooDeep,
            ParseErrorKind::TypeInvalid => DiagnosticId::ParseNestingTooDeep040,
            _ => DiagnosticId::ParseNestingTooDeep030,
        };
        ParseError::from_id(id, kind, span).with_arg("limit", MAX_PARSE_DEPTH.to_string())
    }

    /// Peek at the current grammar token, ignoring trivia without moving the raw cursor.
    fn peek(&self) -> &Token {
        self.peek_at(0)
    }

    /// Peek at the raw current token without skipping trivia.
    fn peek_raw(&self) -> &Token {
        debug_assert!(
            self.pos < self.tokens.len(),
            "parser position must be in bounds"
        );
        &self.tokens[self.pos]
    }

    /// Peek at the non-trivia token `offset` steps ahead without consuming.
    ///
    /// WHY: Distinguishes forms such as `sit name ←` from `sit type name ←`
    /// without consuming tokens.
    ///
    /// Uses the precomputed non-trivia index. When `non_trivia_cursor` is stale,
    /// falls back to binary search from `pos` because this method cannot mutate.
    fn peek_at(&self, offset: usize) -> &Token {
        let start = if self
            .non_trivia_indices
            .get(self.non_trivia_cursor)
            .is_some_and(|&i| i >= self.pos)
            && (self.non_trivia_cursor == 0
                || self.non_trivia_indices[self.non_trivia_cursor - 1] < self.pos)
        {
            self.non_trivia_cursor
        } else {
            self.non_trivia_indices.partition_point(|&i| i < self.pos)
        };
        if let Some(&idx) = self.non_trivia_indices.get(start + offset) {
            return &self.tokens[idx];
        }
        debug_assert!(!self.tokens.is_empty(), "token stream always ends with EOF");
        &self.tokens[self.tokens.len() - 1]
    }

    /// Check the current token's discriminant, ignoring any payload.
    ///
    /// A representative kind is sufficient for payload-bearing tokens: this asks whether a
    /// token is an identifier or literal of that category, not which symbol/value it contains.
    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind)
    }

    /// Check if current token is a specific keyword (exact match).
    fn check_keyword(&self, kw: &TokenKind) -> bool {
        self.peek().kind == *kw
    }

    /// Resolve a symbol to the latin key the parser may claim, gated by the
    /// effective keyword surface.
    ///
    /// Registry-direct fallback returns the source text even for an unknown word; a successful
    /// gate is not proof of a registry entry. Callers must still query the registry or compare
    /// the canonical key they own.
    ///
    /// Registry-direct (`la`/no-pack): the recorded pack key wins, and an
    /// unrecorded spelling falls back to its raw source so tokenless keywords
    /// the lexer deliberately leaves unrecorded still claim through the
    /// registry. Pack-authoritative (non-`la` pack): only pack-declared
    /// spellings — those the lexer recorded a latin key for — may claim; an
    /// undeclared spelling stays an ordinary identifier (`None`).
    fn keyword_claim_id(&self, sym: Symbol) -> Option<KeywordId> {
        self.keyword_claim_key(sym)
            .and_then(KeywordId::from_canonical_key)
    }

    /// Resolve a text spelling to its typed canonical keyword identity under the active
    /// reader-surface gate.
    fn keyword_claim_id_for_text(&self, text: &str) -> Option<KeywordId> {
        self.keyword_claim_key_for_text(text)
            .and_then(KeywordId::from_canonical_key)
    }

    /// Resolve an identifier's canonical Latin key under the active reader-surface gate.
    ///
    /// Returns `None` for spellings the active pack does not claim.
    fn keyword_claim_key(&self, sym: Symbol) -> Option<&str> {
        self.keyword_claim_key_for_text(self.interner.resolve(sym))
    }

    /// `Self::keyword_claim_key` over a resolved spelling, without the
    /// interner hop. Tokenless/contextual keyword claims that hold a source
    /// string (annotation-name dispatch) must route through this same gate so
    /// an undeclared Latin spelling cannot claim under a non-`la` pack.
    ///
    /// A spelling the active surface declares as a *type* is a type and never
    /// falls back to the registry. The fallback below exists for keywords the
    /// active pack leaves unrecorded, and it must not shadow the pack's own
    /// type rows: `nihil` is the null *type* and `nulla` the null
    /// *value*, so the Latin `nihil` type row must not fall back to the
    /// retired `nihil` value alias (registry-direct `la`).
    fn keyword_claim_key_for_text<'a>(&'a self, text: &'a str) -> Option<&'a str> {
        if let Some(latin_key) = self.reader_keyword_latin_keys.get(text) {
            return Some(latin_key);
        }
        if self.reader_type_latin_keys.contains_key(text) {
            return None;
        }
        match self.keyword_surface {
            KeywordSurfaceMode::RegistryDirect => Some(text),
            KeywordSurfaceMode::PackAuthoritative => None,
        }
    }

    /// Resolve the current word's keyword identity through the registry.
    ///
    /// Returns the locale-independent token identity for an identifier claimed through the
    /// reader surface and registry. `None` means the token is not an identifier, the surface
    /// refuses the spelling, or the registry row has no token identity; tokenless contextual
    /// words are handled separately by their canonical keys.
    fn current_keyword_ident(&self) -> Option<TokenKind> {
        self.keyword_ident_at(0)
    }

    /// Resolve a lookahead word to its locale-independent keyword identity.
    fn keyword_ident_at(&self, offset: usize) -> Option<TokenKind> {
        let TokenKind::Ident(sym) = self.peek_at(offset).kind else {
            return None;
        };
        let latin = self.keyword_claim_key(sym)?;
        let kind = lookup_keyword_spec(latin).and_then(|spec| spec.token_kind.clone());
        // `varia` (the writable local) and `in` (the writable parameter) are one
        // binding cell: a pack may spell both with one word, so the identity
        // is shared and every position accepts either key.
        match kind {
            Some(TokenKind::In) => Some(TokenKind::Varia),
            other => other,
        }
    }

    /// Whether lookahead is an infix operator the active pack claims.
    ///
    /// Identity is the registry token, so every pack spelling of `et`, `aut`,
    /// `vel`, and the range infixes counts. Prefix and statement words do not.
    fn active_infix_keyword_at(&self, offset: usize) -> bool {
        matches!(
            self.keyword_ident_at(offset),
            Some(
                TokenKind::Et
                    | TokenKind::Aut
                    | TokenKind::Vel
                    | TokenKind::Ante
                    | TokenKind::Usque
                    | TokenKind::Per
            )
        )
    }

    /// Find an old top-level source conjunction followed by old binder syntax.
    /// Nested boolean expressions are not lockstep separators.
    ///
    /// `source_join_retired` marks the reduction head, whose tight source
    /// cannot absorb a boolean conjunction: its caller scans at a parsed
    /// source boundary or binder head, so a depth-0 `et` is retired. A loop
    /// head may carry one as a nested boolean source, so there a retired `et` binder join must
    /// corroborate it before the old joined head is diagnosed.
    fn retired_lockstep_and(
        &mut self,
        offset: usize,
        source_join_retired: bool,
    ) -> Option<ParseError> {
        let mut i = offset;
        let mut depth = 0usize;
        let mut first_and = None;
        loop {
            let token = self.peek_at(i);
            match token.kind {
                TokenKind::Eof | TokenKind::LBrace | TokenKind::RBrace | TokenKind::Semicolon => {
                    return None;
                }
                TokenKind::Comma if depth == 0 => return None,
                TokenKind::LParen | TokenKind::LBracket => depth += 1,
                TokenKind::RParen | TokenKind::RBracket if depth == 0 => return None,
                TokenKind::RParen | TokenKind::RBracket => depth -= 1,
                _ if depth == 0
                    && matches!(
                        self.keyword_ident_at(i),
                        Some(TokenKind::Sit | TokenKind::Varia)
                    ) =>
                {
                    break;
                }
                _ if depth == 0 && self.keyword_ident_at(i) == Some(TokenKind::Et) => {
                    if source_join_retired {
                        return Some(
                            ParseError::from_id(
                                DiagnosticId::LockstepAndRetired,
                                ParseErrorKind::Expected,
                                token.span,
                            )
                            .with_arg("old", self.keyword_surface(KeywordId::Et))
                            .with_arg("replacement", self.keyword_surface(KeywordId::Cum)),
                        );
                    }
                    first_and.get_or_insert(token.span);
                }
                _ => {}
            }
            i += 1;
        }
        // The binder list after `sit` joins names too. Diagnose a retired `et`
        // from either position, so a mixed head (`ex a cum b sit x et y`) is
        // not silently admitted through the `cum` join loops.
        let checkpoint = self.checkpoint();
        for _ in 0..=i {
            self.advance();
        }
        let mut binder_and = None;
        let mut binder_joined = false;
        while matches!(self.peek().kind, TokenKind::Ident(_)) {
            self.advance();
            if self.check(&TokenKind::Conversio) {
                let span = self.current_span();
                self.advance();
                if self.parse_conversion_tail(span).is_err() {
                    break;
                }
            }
            if !(self.check_keyword_ident(TokenKind::Et)
                || self.is_keyword_key_at(0, KeywordId::Cum))
                || !matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            {
                break;
            }
            binder_joined = true;
            if self.check_keyword_ident(TokenKind::Et) {
                binder_and.get_or_insert(self.current_span());
            }
            self.advance();
        }
        self.restore(checkpoint);
        if !binder_joined {
            return None;
        }
        if first_and.is_some() && !source_join_retired && binder_and.is_none() {
            return None;
        }
        let Some(first_and) = first_and.or(binder_and) else {
            return None;
        };
        Some(
            ParseError::from_id(
                DiagnosticId::LockstepAndRetired,
                ParseErrorKind::Expected,
                first_and,
            )
            .with_arg("old", self.keyword_surface(KeywordId::Et))
            .with_arg("replacement", self.keyword_surface(KeywordId::Cum)),
        )
    }

    /// Check whether the current word is the given keyword, by identity.
    ///
    /// Keywords are locale items: this matches the registry identity, not a
    /// surface spelling, so it holds for any reader pack.
    fn check_keyword_ident(&self, identity: TokenKind) -> bool {
        self.current_keyword_ident() == Some(identity)
    }

    /// Consume the retired `liber` / `free` modifier if present in a callable modifier slot.
    fn eat_retired_liber_modifier(&mut self) -> Option<(&'static str, Span)> {
        let word = if self.current_ident_is("free") {
            "free"
        } else if self.current_ident_is("liber") {
            "liber"
        } else {
            return None;
        };
        self.advance();
        Some((word, self.previous_span()))
    }

    /// Build the structured migration diagnostic for retired `free` / `liber` modifiers.
    fn retired_liber_modifier_error(word: &str, span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ModifierLiberRetired,
            ParseErrorKind::Expected,
            span,
        )
        .with_arg("word", word)
    }

    /// Parse optional `captura`/`purus`/`immutata`/`generis`
    /// (`capture`/`pure`/`readonly`/`static`) postfix modifiers in any order,
    /// rejecting duplicates of any modifier, retired `liber`/`free`, and
    /// `arena` with the caller's diagnostic (`ArenaOnClosure` or
    /// `ArenaOnFunctionType`).
    fn parse_callable_purity_modifiers(
        &mut self,
        arena_rejection: DiagnosticId,
    ) -> Result<(bool, bool, bool, bool), ParseError> {
        let mut is_capturing = false;
        let mut is_pure = false;
        let mut is_readonly = false;
        let mut is_static = false;
        loop {
            if self.eat_keyword_ident(TokenKind::Captura) {
                if is_capturing {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_capturing = true;
            } else if let Some((word, span)) = self.eat_retired_liber_modifier() {
                return Err(Self::retired_liber_modifier_error(word, span));
            } else if self.eat_keyword_ident(TokenKind::Purus) {
                if is_pure {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_pure = true;
            } else if self.eat_keyword_ident(TokenKind::Immutata) {
                if is_readonly {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_readonly = true;
            } else if self.eat_keyword_ident(TokenKind::Generis) {
                if is_static {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_static = true;
            } else if self.eat_identifier_text(KeywordId::Arena) {
                return Err(ParseError::from_id(
                    arena_rejection,
                    ParseErrorKind::DeclarationInvalid,
                    self.previous_span(),
                ));
            } else {
                break;
            }
        }
        Ok((is_capturing, is_pure, is_readonly, is_static))
    }

    /// Whether the current word is the generator posture (`fiunt`).
    ///
    /// Entry points and suite hooks complete once, so they refuse generator
    /// postures. The caller supplies the named refusal issue.
    fn at_generator_posture(&self) -> bool {
        self.check_keyword_ident(TokenKind::Fiunt) || self.check_keyword_ident(TokenKind::Flumen)
    }

    /// Build a named refusal for a generator posture in a non-streaming slot.
    fn generator_posture_refused(id: DiagnosticId, kind: ParseErrorKind, span: Span) -> ParseError {
        ParseError::from_id(id, kind, span)
    }

    /// Check whether the current word is a keyword claimed for the given owner.
    ///
    /// Owner queries (param mode, declaration introducer, predicate operator,
    /// …) are registry-driven and locale-independent.
    fn check_keyword_in_owner(&self, owner: KeywordOwner) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let Some(latin) = self.keyword_claim_key(sym) else {
            return false;
        };
        matches!(
            lookup_keyword_spec(latin),
            Some(spec)
                if matches!(
                    spec.scope,
                    KeywordScope::Contextual(owners) if owners.contains(&owner)
                )
        )
    }

    /// Same as `Self::check_keyword_ident` but on the raw token stream —
    /// no trivia skipping. Used for same-line guards (`iace … si cond`,
    /// `mori … si cond`) where an intervening newline means the word starts a
    /// new statement instead of this statement's guard.
    fn peek_raw_keyword_is(&self, id: KeywordId) -> bool {
        let latin_key = id.canonical_key();
        match self.peek_raw().kind {
            TokenKind::Ident(sym) => {
                let source = self.interner.resolve(sym);
                if let Some(recorded) = self.reader_keyword_latin_keys.get(source) {
                    return recorded == latin_key;
                }
                match self.keyword_surface {
                    KeywordSurfaceMode::RegistryDirect => source == latin_key,
                    KeywordSurfaceMode::PackAuthoritative => false,
                }
            }
            ref kind => KeywordId::from_token_kind(kind) == Some(id),
        }
    }

    /// Whether the contextual `siste` token is followed by a statement terminator.
    fn carried_stop_ends_statement(&self) -> bool {
        self.raw_newline_after_current_word()
            || matches!(
                self.peek_at(1).kind,
                TokenKind::RBrace | TokenKind::Semicolon | TokenKind::Eof
            )
    }

    /// Whether a raw `Newline` token occurs after the current grammar token and before the next.
    fn raw_newline_after_current_word(&self) -> bool {
        let current_word = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let Some(&current_index) = self.non_trivia_indices.get(current_word) else {
            return false;
        };
        let end = self
            .non_trivia_indices
            .get(current_word + 1)
            .copied()
            .unwrap_or(self.tokens.len());
        self.tokens[current_index + 1..end]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Whether a raw `Newline` token occurs between the current raw position
    /// and the next non-trivia token.
    ///
    /// WHY: Same-line guards that pair a trivia-skipping keyword peek
    /// (`Self::check_keyword_ident`) with a raw-stream check need to know
    /// whether the peeked word is still on the current logical line. A
    /// trailing `#` comment sits between the consumed token and the newline
    /// it terminates at, so a one-token raw peek sees the comment, not the
    /// newline; scanning the raw span to the next word sees through it.
    fn raw_newline_before_next_word(&self) -> bool {
        let next_word = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let end = self
            .non_trivia_indices
            .get(next_word)
            .copied()
            .unwrap_or(self.tokens.len());
        self.tokens[self.pos..end]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Consume the next grammar token, discarding any preceding trivia from the raw cursor.
    ///
    /// Call only when a non-EOF token is available; EOF is not consumed and the returned
    /// reference is computed from the preceding raw position. Boundary code must capture trivia
    /// before calling this helper, because advancing does not attach skipped comments itself.
    ///
    /// Any `Ident` matching a deprecated keyword spelling is recorded as a claimed keyword use;
    /// ordinary identifier slots and error-recovery skips call [`Self::advance_non_keyword`].
    fn advance(&mut self) -> &Token {
        self.record_deprecated_keyword_at_current();
        self.advance_non_keyword()
    }

    /// Advance one non-trivia token without recording a deprecated keyword claim.
    ///
    /// Use this for ordinary user identifier slots (`parse_ident`, `parse_contextual_ident`,
    /// declaration names, raw annotation args, JSON literals) and error-recovery skipping so
    /// variables or names sharing a deprecated keyword spelling do not false-positive.
    fn advance_non_keyword(&mut self) -> &Token {
        if self.non_trivia_cursor < self.non_trivia_indices.len() {
            let idx = self.non_trivia_indices[self.non_trivia_cursor];
            if idx >= self.pos {
                self.pos = idx;
            } else {
                self.sync_non_trivia_cursor();
                if self.non_trivia_cursor < self.non_trivia_indices.len() {
                    self.pos = self.non_trivia_indices[self.non_trivia_cursor];
                }
            }
        } else {
            while self.pos < self.tokens.len() && self.tokens[self.pos].kind.is_trivia() {
                self.pos += 1;
            }
        }
        if !self.is_at_end() {
            self.pos += 1;
            if self.non_trivia_cursor < self.non_trivia_indices.len()
                && self.non_trivia_indices[self.non_trivia_cursor] < self.pos
            {
                self.non_trivia_cursor += 1;
            }
        }
        &self.tokens[self.pos - 1]
    }

    /// Advance one token without skipping trivia.
    ///
    /// EDGE: The guard is raw-bounds (`pos < tokens.len()`) rather than
    /// `Parser::is_at_end`, which skips trivia. At a position where only
    /// trivia followed by EOF remains, `is_at_end` is already true but the
    /// trivia tokens must still be consumable (e.g. block/program end-trivia
    /// capture). Callers doing further raw peeks must stop before consuming EOF, since raw
    /// consumption can move `pos` past that sentinel.
    fn advance_raw(&mut self) -> &Token {
        if self.pos < self.tokens.len() {
            self.pos += 1;
            while self.non_trivia_cursor < self.non_trivia_indices.len()
                && self.non_trivia_indices[self.non_trivia_cursor] < self.pos
            {
                self.non_trivia_cursor += 1;
            }
        }
        &self.tokens[self.pos - 1]
    }

    /// Collect leading trivia at a statement or declaration boundary.
    ///
    /// Order: comments and newlines in source order, stopping at the first
    /// non-trivia token. One lexer `Newline` token becomes one `Trivia::Newline`.
    /// An empty vector means no raw trivia precedes this boundary. The caller must attach
    /// the returned trivia to syntax so the final comment-ownership check can account for it.
    pub(crate) fn parse_leading_trivia(&mut self) -> Vec<Trivia> {
        let mut trivia = Vec::new();

        while matches!(
            self.peek_raw().kind,
            TokenKind::LineComment(_) | TokenKind::Newline
        ) {
            match self.advance_raw().kind {
                TokenKind::LineComment(text) => {
                    let span = self.previous_span();
                    trivia.push(Trivia::CommentLine(CommentLine { text, span }));
                }
                TokenKind::Newline => {
                    let span = self.previous_span();
                    trivia.push(Trivia::Newline(Newline { span }));
                }
                _ => break,
            }
        }

        trivia
    }

    /// Consume an inline comment only at a caller-verified legal boundary.
    ///
    /// Inline tokens remain trivia for ordinary grammar lookahead, but they
    /// are deliberately excluded from leading-trivia collection. If no
    /// boundary helper consumes one, `claim` reports it as LEX007.
    pub(crate) fn parse_inline_comment(&mut self) -> Option<CommentLine> {
        let TokenKind::InlineLineComment(text) = self.peek_raw().kind else {
            return None;
        };
        let span = self.advance_raw().span;
        Some(CommentLine { text, span })
    }

    /// Collect trivia immediately before a structural end boundary.
    ///
    /// WHY: A `LineComment`/`Newline` run before a consuming `}` or before EOF
    /// is backward-attached to the block/program end rather than forward to a
    /// following statement. The token shape is identical to
    /// `Parser::parse_leading_trivia`, but the semantic owner differs.
    pub(crate) fn parse_block_end_trivia(&mut self) -> Vec<Trivia> {
        self.parse_leading_trivia()
    }

    /// Whether a non-closing token plausibly starts another item for missing-comma diagnostics.
    ///
    /// This is a recovery heuristic, not a complete expression/type parser. Callers retain
    /// responsibility for diagnosing a token that is neither an entry start nor their closer.
    fn starts_item_list_entry(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Ident(_)
                | TokenKind::Underscore(_)
                | TokenKind::Integer(_)
                | TokenKind::BigInteger(_)
                | TokenKind::Infinity
                | TokenKind::FloatText { .. }
                | TokenKind::MathAtom(_)
                | TokenKind::String(_)
                | TokenKind::AsciiString(_)
                | TokenKind::BacktickString(_)
                | TokenKind::BytesString(_)
                | TokenKind::RegexString(_)
                | TokenKind::LParen
                | TokenKind::LBrace
                | TokenKind::LBracket
                | TokenKind::Minus
                | TokenKind::At
        )
    }

    /// Consume a discriminant-matched grammar token, leaving the cursor untouched on mismatch.
    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consume an exact token kind; unlike `eat_keyword_ident`, this does not claim identifiers.
    fn eat_keyword(&mut self, kw: &TokenKind) -> bool {
        if self.check_keyword(kw) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Record a deprecated keyword spelling if `sym` at `span` is one.
    fn record_deprecated_keyword_symbol(&mut self, sym: Symbol, span: Span) {
        if self.reader_deprecated_keywords.is_empty() {
            return;
        }
        let alias = self.interner.resolve(sym);
        let Some(entry) = self.reader_deprecated_keywords.get(alias) else {
            return;
        };
        self.push_deprecated_spelling(
            DeprecatedSpellingUseKind::Keyword,
            alias.to_owned(),
            entry.clone(),
            span,
        );
    }

    /// Record a deprecated keyword spelling if the current token is one.
    fn record_deprecated_keyword_at_current(&mut self) {
        if self.reader_deprecated_keywords.is_empty() {
            return;
        }
        let token = self.peek();
        let span = token.span;
        let TokenKind::Ident(sym) = token.kind else {
            return;
        };
        self.record_deprecated_keyword_symbol(sym, span);
    }

    /// Record a deprecated type spelling at `span` if `source` is one and is not shadowed.
    fn record_deprecated_type_at(&mut self, span: Span, source: &str) {
        if self.reader_deprecated_types.is_empty() {
            return;
        }
        if self.declared_type_names.contains(source) || self.imported_type_names.contains(source) {
            return;
        }
        let Some(entry) = self.reader_deprecated_types.get(source) else {
            return;
        };
        self.push_deprecated_spelling(
            DeprecatedSpellingUseKind::Type,
            source.to_owned(),
            entry.clone(),
            span,
        );
    }

    /// Append a deduplicated deprecated spelling occurrence.
    fn push_deprecated_spelling(
        &mut self,
        kind: DeprecatedSpellingUseKind,
        alias: String,
        entry: DeprecatedSpellingEntry,
        span: Span,
    ) {
        if self
            .deprecated_spellings
            .iter()
            .any(|existing| existing.span == span && existing.kind == kind)
        {
            return;
        }
        self.deprecated_spellings.push(DeprecatedSpellingUse {
            kind,
            alias,
            key: entry.key,
            replacement: entry.replacement,
            retired: entry.retired,
            span,
        });
    }

    /// Consume the current token as a claimed keyword, recording any deprecated spelling.
    fn advance_keyword(&mut self) -> &Token {
        self.advance()
    }

    /// Consume the current word when it is the given keyword identity.
    fn eat_keyword_ident(&mut self, identity: TokenKind) -> bool {
        if self.check_keyword_ident(identity) {
            self.advance_keyword();
            true
        } else {
            false
        }
    }

    /// Whether the next identifier is a type-pattern candidate, without consuming it.
    ///
    /// Reader type rows, pre-scanned declarations and selective imports, numeric-width type
    /// sugar, and canonical type words all qualify. The sets are file-wide and unresolved;
    /// semantic analysis decides whether the candidate is a valid type/variant for this match.
    /// Canonical Latin words also qualify on sealed reader surfaces so `parse_type` can issue
    /// a wrong-locale diagnostic rather than silently introducing a value binding.
    ///
    /// This heuristic belongs to `casu` atoms. The right-hand side of `est`/`non est` always
    /// parses as a type and does not use this classification.
    fn peek_starts_type_name(&self) -> bool {
        if (self.check_keyword_ident(TokenKind::Fiet)
            || self.check_keyword_ident(TokenKind::Fiunt)
            || self.check_keyword_ident(TokenKind::Flumen))
            && matches!(self.peek_at(1).kind, TokenKind::LtAscii)
        {
            return true;
        }
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let source = self.interner.resolve(sym);
        if self.reader_type_latin_keys.contains_key(source) {
            return true;
        }
        if self.declared_type_names.contains(source) {
            return true;
        }
        if self.imported_type_names.contains(source) {
            return true;
        }
        // Width markers must reach type parsing even without a reader type row; otherwise a
        // pattern such as `casu u8` would become an ordinary name pattern.
        if radix_types::numeric_width::is_numeric_width_type_sugar(source) {
            return true;
        }
        // Retired integer type words also reach type parsing so `case int` reports the
        // retirement instead of silently becoming an ordinary name pattern.
        if radix_lexer::retired_int_type_word(source) {
            return true;
        }
        self.is_latin_type_word(source)
    }

    /// Consume an identifier claiming the requested canonical contextual spelling.
    ///
    /// Reader maps translate authored spellings before comparison; only registry-direct mode
    /// permits raw-source fallback. No general keyword-owner reservation is applied here, so
    /// the caller must invoke this only in the grammar slot that owns the contextual word.
    fn eat_identifier_text(&mut self, id: KeywordId) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let text = id.canonical_key();
        let source = self.interner.resolve(sym);
        let matches_text = if let Some(latin_key) = self.reader_keyword_latin_keys.get(source) {
            latin_key == text
        } else {
            match self.keyword_surface {
                KeywordSurfaceMode::RegistryDirect => source == text,
                KeywordSurfaceMode::PackAuthoritative => false,
            }
        };
        if !matches_text {
            return false;
        }
        self.advance_keyword();
        true
    }

    /// Parse the required `lane`, `group`, or `ordered` directive word after a `filum` clause head.
    ///
    /// The word after `thread` (la `filum`) is a directive, not a binding:
    /// `lane`, `group`, and `ordered` are spelled the same in every reader locale,
    /// and all stay ordinary identifiers everywhere else. Any other word is
    /// refused `thread_mode_unknown` with the word that was written; a
    /// non-word token (end of input, a closer, punctuation, a literal) is
    /// `thread_mode_missing`. The clause binds no name.
    pub(crate) fn parse_thread_lane_directive(&mut self) -> Result<Ident, ParseError> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return Err(ParseError::from_id(
                DiagnosticId::ThreadModeMissing,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        };
        let word = self.interner.resolve(sym);
        if word != "lane" && word != "group" && word != "ordered" {
            return Err(ParseError::from_id(
                DiagnosticId::ThreadModeUnknown,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("word", word.to_owned()));
        }
        self.parse_ident()
    }

    /// Classify an unqualified type head against the active reader pack while
    /// preserving the authored identifier for built-in and user-declared types.
    ///
    /// Built-in type heads keep their authored reader spelling (for example
    /// English `int`, `list`, `none`) and return `Some(BuiltinTypeHead)` so
    /// semantic resolution can consult user/imported bindings under the authored
    /// spelling before dispatching to the built-in. Non-`BuiltinTypeHead` reader
    /// rows (such as fault families or tensor edge policies) continue to map to
    /// their canonical identity. Sealed non-Latin surfaces still diagnose
    /// unshadowed Latin type words while exempting declared/imported names.
    fn classify_unqualified_type_head(
        &mut self,
        ident: Ident,
    ) -> (Ident, Option<radix_types::BuiltinTypeHead>) {
        let source = self.interner.resolve(ident.name);
        if let Some(latin_key) = self.reader_type_latin_keys.get(source).cloned() {
            let source_owned = source.to_owned();
            self.record_deprecated_type_at(ident.span, &source_owned);
            if let Some(head) = radix_types::BuiltinTypeHead::from_canonical_name(&latin_key) {
                return (ident, Some(head));
            }
            return (self.keyword_ident(&latin_key, ident.span), None);
        }
        let source_owned = source.to_owned();
        if !self.declared_type_names.contains(&source_owned)
            && !self.imported_type_names.contains(&source_owned)
            && radix_lexer::retired_int_type_word(&source_owned)
        {
            let replacement = self
                .expected_type_surface_for_hint("signatus")
                .unwrap_or_else(|| "signatus".to_owned());
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::IntTypeSpellingRetired,
                    ParseErrorKind::TypeInvalid,
                    ident.span,
                )
                .with_arg("spelling", &source_owned)
                .with_fix(DiagnosticFix::single(
                    FixApplicability::MachineApplicable,
                    ident.span,
                    replacement,
                )),
            );
            return (ident, Some(radix_types::BuiltinTypeHead::Signed));
        }
        self.reject_foreign_type_word(&source_owned, ident.span);
        if self.keyword_surface == KeywordSurfaceMode::PackAuthoritative
            && !self.has_latin_fallback
            && (self.declared_type_names.contains(&source_owned)
                || self.imported_type_names.contains(&source_owned))
        {
            return (ident, None);
        }
        let head = radix_types::BuiltinTypeHead::from_canonical_name(&source_owned);
        (ident, head)
    }

    /// Canonicalize a reader type spelling while preserving its authored source span.
    ///
    /// Unmapped names are returned unchanged, but sealed surfaces can append a wrong-locale
    /// diagnostic for a foreign built-in type word. User-declared/imported names are exempt.
    fn canonical_type_ident(&mut self, ident: Ident) -> Ident {
        let source = self.interner.resolve(ident.name);
        let Some(latin_key) = self.reader_type_latin_keys.get(source).cloned() else {
            let source = source.to_owned();
            self.reject_foreign_type_word(&source, ident.span);
            return ident;
        };
        let source_owned = source.to_owned();
        self.record_deprecated_type_at(ident.span, &source_owned);
        self.keyword_ident(&latin_key, ident.span)
    }

    /// Resolve a canonical keyword key to the active reader's spelling for a wrong-locale hint.
    ///
    /// Pack-authoritative surfaces do not fall back to canonical Latin when a minimal pack omits
    /// a row; registry-direct (`la`) falls back to the canonical Latin key.
    fn expected_keyword_surface_for_hint(&self, latin_key: &str) -> Option<String> {
        match self.keyword_surface {
            KeywordSurfaceMode::PackAuthoritative => {
                self.reader_keyword_surfaces.get(latin_key).cloned()
            }
            KeywordSurfaceMode::RegistryDirect => Some(
                self.reader_keyword_surfaces
                    .get(latin_key)
                    .cloned()
                    .unwrap_or_else(|| latin_key.to_owned()),
            ),
        }
    }

    /// Resolve a canonical type key to the active reader's spelling for a wrong-locale hint.
    ///
    /// Pack-authoritative surfaces do not fall back to canonical Latin when a minimal pack omits
    /// a row; registry-direct (`la`) falls back to the canonical Latin key.
    fn expected_type_surface_for_hint(&self, latin_key: &str) -> Option<String> {
        match self.keyword_surface {
            KeywordSurfaceMode::PackAuthoritative => self
                .reader_type_surfaces
                .get(latin_key)
                .cloned()
                .or_else(|| {
                    (latin_key == KeywordId::Fiet.canonical_key()
                        || latin_key == KeywordId::Fiunt.canonical_key())
                    .then(|| self.expected_keyword_surface_for_hint(latin_key))
                    .flatten()
                }),
            KeywordSurfaceMode::RegistryDirect => Some(
                self.reader_type_surfaces
                    .get(latin_key)
                    .cloned()
                    .unwrap_or_else(|| latin_key.to_owned()),
            ),
        }
    }

    /// Collect candidate canonical keyword identities for a foreign word not claimed by the
    /// active reader pack.
    fn foreign_keyword_candidates(&self, source: &str) -> Vec<KeywordId> {
        if self.reader_keyword_latin_keys.contains_key(source) {
            return Vec::new();
        }
        if self.keyword_surface == KeywordSurfaceMode::RegistryDirect
            && lookup_keyword_spec(source).is_some()
        {
            return Vec::new();
        }
        let mut candidates = Vec::new();
        if self.keyword_surface == KeywordSurfaceMode::PackAuthoritative
            && let Some(spec) = lookup_keyword_spec(source)
        {
            candidates.push(spec.id);
        }
        for id in radix_lexer::lookup_foreign_keyword_surfaces(source) {
            if !candidates.contains(&id) {
                candidates.push(id);
            }
        }
        candidates
    }

    /// Seal a foreign built-in type word on any locale surface (Latin or non-Latin).
    ///
    /// Active-pack type words, declared/imported user types, and canonical Latin type words
    /// under `RegistryDirect` or explicit `has_latin_fallback` remain accepted.
    fn reject_foreign_type_word(&mut self, source: &str, span: Span) {
        if self.declared_type_names.contains(source)
            || self.imported_type_names.contains(source)
            || self.reader_type_latin_keys.contains_key(source)
        {
            return;
        }
        if self.is_latin_type_word(source) {
            if self.keyword_surface == KeywordSurfaceMode::PackAuthoritative
                && !self.has_latin_fallback
            {
                let mut error = ParseError::from_id(
                    DiagnosticId::WrongLocaleType,
                    ParseErrorKind::TypeInvalid,
                    span,
                )
                .with_arg("type", source);
                if let Some(expected) = self.expected_type_surface_for_hint(source) {
                    error = error.with_arg("expected", expected);
                }
                self.errors.push(error);
            }
            return;
        }

        // Check installed non-Latin pack type surfaces (unique canonical type key).
        let mut type_matches = radix_lexer::lookup_foreign_type_surfaces(source);
        if let Some(canonical_key) = type_matches.next() {
            if type_matches.next().is_none()
                && let Some(expected) = self.expected_type_surface_for_hint(canonical_key)
                && expected != source
            {
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::WrongLocaleType,
                        ParseErrorKind::TypeInvalid,
                        span,
                    )
                    .with_arg("type", source)
                    .with_arg("expected", expected),
                );
            }
            return;
        }

        // Check keyword-backed type heads from non-Latin packs.
        if self.reader_keyword_latin_keys.contains_key(source) {
            return;
        }
        let mut kw_type_matches =
            radix_lexer::lookup_foreign_keyword_surfaces(source).filter(|id| {
                matches!(
                    id,
                    KeywordId::Iuncta
                        | KeywordId::Modulus
                        | KeywordId::Fiet
                        | KeywordId::Fiunt
                        | KeywordId::Flumen
                )
            });
        if let Some(id) = kw_type_matches.next()
            && kw_type_matches.next().is_none()
            && let Some(expected) = self.expected_keyword_surface_for_hint(id.canonical_key())
            && expected != source
        {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::WrongLocaleType,
                    ParseErrorKind::TypeInvalid,
                    span,
                )
                .with_arg("type", source)
                .with_arg("expected", expected),
            );
        }
    }

    /// Authored source spelling of the current word, when it is an identifier.
    ///
    /// Returns `"nulla"` as a diagnostic fallback when the token is not an identifier.
    /// Keyword token *kinds* carry no spelling, but pack-aware lexing emits
    /// every declared spelling as an `Ident` with its identity recorded beside
    /// it, so the authored word is recoverable where a diagnostic must name it.
    fn current_ident_source(&self) -> String {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => KeywordId::Nulla.canonical_key().to_owned(),
        }
    }

    /// Whether the current identifier is the null *type* in the active reader surface.
    ///
    /// Accepts the pack's `nihil` type row, or unshadowed canonical Latin `nihil` so a sealed
    /// surface can report a wrong-locale type word. The null *value* keyword is not matched.
    fn check_null_type_word(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let text = self.interner.resolve(sym);
        let nihil = radix_types::BuiltinTypeHead::Primitive(radix_types::Primitive::None);
        match self.reader_type_latin_keys.get(text) {
            Some(latin) => radix_types::BuiltinTypeHead::from_canonical_name(latin) == Some(nihil),
            // The Latin word in a surface whose pack names the null type
            // otherwise still reads as the null type here, so a sealed file's
            // `casu nihil` reaches `reject_latin_type_word` instead of
            // binding the word as a pattern name; a declared or imported
            // `nihil` stays an ordinary name.
            None => {
                radix_types::BuiltinTypeHead::from_canonical_name(text) == Some(nihil)
                    && !self.declared_type_names.contains(text)
                    && !self.imported_type_names.contains(text)
            }
        }
    }

    /// Active surface spelling of the null *type*.
    ///
    /// Falls back to the canonical Latin `nihil` when the active surface
    /// declares no type rows (registry-direct Latin).
    fn null_type_surface(&self) -> String {
        let key =
            radix_types::BuiltinTypeHead::Primitive(radix_types::Primitive::None).canonical_name();
        self.reader_type_surfaces
            .get(key)
            .cloned()
            .unwrap_or_else(|| key.to_owned())
    }

    /// Active surface spelling of a typed canonical keyword identity.
    ///
    /// Falls back to the canonical word when the active surface declares no
    /// keyword rows (registry-direct Latin).
    fn keyword_surface(&self, id: KeywordId) -> String {
        let latin = id.canonical_key();
        self.reader_keyword_surfaces
            .get(latin)
            .cloned()
            .unwrap_or_else(|| latin.to_owned())
    }

    /// Active surface spelling of the null *value* literal.
    ///
    /// The pack word whose identity is `nulla`; the canonical Latin `nulla`
    /// when the active surface declares no keyword rows (registry-direct Latin).
    fn null_value_surface(&self) -> String {
        self.keyword_surface(KeywordId::Nulla)
    }

    /// Whether `source` is a canonical Latin type word.
    ///
    /// Derived from data, never a second hand-typed list: the static Latin
    /// primitive, collection and tensor-family rows, every Latin type identity
    /// the active pack declares (`reader_type_surfaces`, which carries the
    /// width-policy, relational and conversation rows), and the keyword-registry
    /// words that fill type slots (`nihil`, `modulus`, `iuncta`).
    fn is_latin_type_word(&self, source: &str) -> bool {
        // Parameterized numeric heads have no row in `primitive_type_specs` but
        // remain canonical Latin type words for parser claims and locale sealing.
        matches!(source, "signatus" | "insignatus" | "bits" | "decimalis")
            || radix_types::lookup_primitive_type_spec(source).is_some()
            || radix_types::lookup_collection_type_spec(source).is_some()
            || radix_types::lookup_tensor_family_type_spec(source).is_some()
            || self.reader_type_surfaces.contains_key(source)
            || matches!(
                lookup_keyword_spec(source).and_then(|spec| spec.token_kind.clone()),
                Some(TokenKind::Nulla | TokenKind::Modulus | TokenKind::Iuncta)
            )
    }

    /// Require a discriminant-matched grammar token under a caller-supplied catalog issue.
    ///
    /// Success consumes the token; failure leaves the cursor unchanged and reports `Expected`
    /// at the next grammar token. The supplied issue carries the grammar-specific meaning.
    fn expect_issue(&mut self, kind: &TokenKind, id: DiagnosticId) -> Result<&Token, ParseError> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            Err(ParseError::from_id(
                id,
                ParseErrorKind::Expected,
                self.current_span(),
            ))
        }
    }

    /// Hint at the active locale's spelling when a foreign keyword occupies a required keyword slot.
    ///
    /// Called only by grammar branches that already require a keyword, so it never reserves
    /// foreign-looking identifiers in expression or name positions. A non-empty `allowed` list
    /// accepts only those identities; an unrelated candidate keeps the caller's diagnostic.
    /// An empty list still resolves a unique match across every foreign candidate.
    fn wrong_locale_keyword_error(&self, allowed: &[KeywordId]) -> Option<ParseError> {
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return None;
        };
        let source = self.interner.resolve(symbol);
        let candidates = self.foreign_keyword_candidates(source);
        if candidates.is_empty() {
            return None;
        }
        let resolve_unique = |ids: &[KeywordId]| -> Option<String> {
            let mut matched: Option<String> = None;
            for id in ids {
                let Some(expected) = self.expected_keyword_surface_for_hint(id.canonical_key())
                else {
                    continue;
                };
                if expected == source {
                    continue;
                }
                if let Some(existing) = &matched {
                    if existing != &expected {
                        return None;
                    }
                } else {
                    matched = Some(expected);
                }
            }
            matched
        };
        let expected = if !allowed.is_empty() {
            let constrained: Vec<KeywordId> = candidates
                .iter()
                .copied()
                .filter(|id| allowed.contains(id))
                .collect();
            if constrained.is_empty() {
                return None;
            }
            resolve_unique(&constrained)?
        } else {
            resolve_unique(&candidates)?
        };
        Some(
            ParseError::from_id(
                DiagnosticId::WrongLocaleKeyword,
                ParseErrorKind::ExpressionInvalid,
                self.current_span(),
            )
            .with_arg("keyword", source)
            .with_arg("expected", expected),
        )
    }

    /// Require the current word to be the given keyword identity.
    ///
    /// The diagnostic names the stable `expected_keyword` issue; the expected
    /// word travels as a `keyword` arg in the active locale's spelling (the
    /// canonical Latin word when the active surface declares no keyword rows),
    /// so the renderer owns the prose. Success consumes the identifier; failure does not.
    fn expect_keyword_ident(&mut self, identity: TokenKind) -> Result<(), ParseError> {
        // The static registry gives every keyword identity a canonical
        // spelling; the fallback only guards non-keyword misuse.
        let keyword_id = KeywordId::from_token_kind(&identity);
        if self.check_keyword_ident(identity) {
            self.advance_keyword();
            Ok(())
        } else {
            let allowed: &[KeywordId] = match &keyword_id {
                Some(id) => std::slice::from_ref(id),
                None => &[],
            };
            if let Some(error) = self.wrong_locale_keyword_error(allowed) {
                return Err(error);
            }
            let keyword =
                keyword_id.map_or_else(|| "keyword".to_owned(), |id| self.keyword_surface(id));
            Err(ParseError::from_id(
                DiagnosticId::ExpectedKeyword,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("keyword", keyword))
        }
    }

    /// Require a keyword identity under a site-specific issue name (sites
    /// whose prose says more than the bare expected keyword).
    ///
    /// As with `expect_keyword_ident`, mismatch does not advance; this error omits the generic
    /// keyword argument because the named issue describes the expected grammar slot.
    fn expect_keyword_issue(
        &mut self,
        identity: TokenKind,
        id: DiagnosticId,
    ) -> Result<(), ParseError> {
        let keyword_id = KeywordId::from_token_kind(&identity);
        if self.check_keyword_ident(identity) {
            self.advance_keyword();
            Ok(())
        } else {
            let allowed: &[KeywordId] = match &keyword_id {
                Some(kw) => std::slice::from_ref(kw),
                None => &[],
            };
            if let Some(error) = self.wrong_locale_keyword_error(allowed) {
                Err(error)
            } else {
                Err(ParseError::from_id(
                    id,
                    ParseErrorKind::Expected,
                    self.current_span(),
                ))
            }
        }
    }

    /// Whether grammar lookahead has reached EOF, including through trailing trivia.
    fn is_at_end(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Eof)
    }

    /// Byte span of the next grammar token, not of any skipped trivia.
    fn current_span(&self) -> Span {
        self.peek().span
    }

    /// Span of the last raw token consumed, including trivia, or the default span at position zero.
    fn previous_span(&self) -> Span {
        if self.pos > 0 {
            self.tokens[self.pos - 1].span
        } else {
            Span::default()
        }
    }

    /// Expectation failure identified by a central-registry [`DiagnosticId`].
    fn expected_issue_error(id: DiagnosticId, span: Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, span)
    }

    /// Expectation failure whose prose names candidate keywords in the active
    /// reader surface.
    ///
    /// Each Latin keyword becomes a named arg carrying
    /// `Parser::keyword_surface`'s spelling, so a pack row can render
    /// `{fixum}`/`{varia}` (and similar) instead of hard-coding Latin words
    /// into a non-Latin reader locale.
    fn expected_issue_with_keywords(
        &self,
        id: DiagnosticId,
        span: Span,
        keywords: &[KeywordId],
    ) -> ParseError {
        let mut error = Self::expected_issue_error(id, span);
        for &kw in keywords {
            error = error.with_arg(kw.canonical_key(), self.keyword_surface(kw));
        }
        error
    }

    /// Trailing-comma diagnostic shared by every item-list separator.
    fn item_list_trailing_comma_error(span: Span, position: &'static str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ItemListTrailingComma,
            ParseErrorKind::Expected,
            span,
        )
        .with_arg("family", "item_list")
        .with_arg("position", position)
    }

    /// Missing-separator diagnostic shared by every item-list separator.
    fn item_list_missing_separator_error(span: Span, position: &'static str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ItemListMissingSeparator,
            ParseErrorKind::Expected,
            span,
        )
        .with_arg("family", "item_list")
        .with_arg("position", position)
        .with_arg("expected", "comma between items")
    }

    /// Consume the separator after an item-list entry.
    ///
    /// Item lists are strict: a comma is required before another entry and is
    /// forbidden immediately before the closing delimiter. The caller keeps
    /// ownership of the loop so lists with contextual boundaries can use the
    /// same diagnostic contract. `Ok(true)` means a comma was consumed; `Ok(false)` means no
    /// comma was found. Closing delimiters are left untouched; the caller must still require
    /// them, because an unrecognized non-entry token also yields `Ok(false)`.
    fn consume_item_separator(
        &mut self,
        end: &TokenKind,
        position: &'static str,
    ) -> Result<bool, ParseError> {
        self.consume_item_separator_before(std::slice::from_ref(end), position)
    }

    /// Variant of `consume_item_separator` for contextual lists with multiple closing tokens.
    ///
    /// Consumes a comma before checking for a trailing-comma error. Without a comma, only
    /// recognized entry starts receive the shared missing-separator error; EOF and other
    /// tokens are left for the enclosing grammar's closer or syntax checks.
    fn consume_item_separator_before(
        &mut self,
        ends: &[TokenKind],
        position: &'static str,
    ) -> Result<bool, ParseError> {
        if self.eat(&TokenKind::Comma) {
            let comma_span = self.previous_span();
            if ends.iter().any(|end| self.check(end)) {
                let error = Self::item_list_trailing_comma_error(comma_span, position);
                let error = if position.starts_with("json_") {
                    error.with_arg(
                        "migration_help",
                        "remove the trailing comma; JSON follows RFC 8259",
                    )
                } else {
                    error
                };
                return Err(error);
            }
            return Ok(true);
        }

        if !ends.iter().any(|end| self.check(end))
            && !self.is_at_end()
            && self.starts_item_list_entry()
        {
            return Err(Self::item_list_missing_separator_error(
                self.current_span(),
                position,
            ));
        }

        Ok(false)
    }

    /// Reject a separator after a list's final rest item.
    fn reject_item_list_comma_after_last(
        &mut self,
        position: &'static str,
    ) -> Result<(), ParseError> {
        if self.eat(&TokenKind::Comma) {
            let comma_span = self.previous_span();
            return Err(Self::item_list_trailing_comma_error(comma_span, position));
        }
        Ok(())
    }

    /// Whether the parser sits at a boundary that terminates an expression
    /// list (`}`/EOF, a same-line break, a `cape` clause, or a statement-start
    /// keyword). `cape` is explicit here because, unlike a statement start,
    /// it is deliberately absent from `Self::is_recovery_boundary`.
    fn at_expression_list_boundary(&self) -> bool {
        self.is_at_end()
            || self.check(&TokenKind::RBrace)
            || self.raw_newline_before_next_word()
            || self.check_keyword_ident(TokenKind::Cape)
            || self.is_recovery_boundary(&self.peek().kind)
    }

    /// Consume a separator for an expression list terminated by a statement
    /// boundary rather than a punctuation delimiter.
    ///
    /// `Ok(true)` consumes a comma before another entry; `Ok(false)` leaves a boundary untouched.
    /// A comma immediately before a boundary is an error, as is any non-boundary without a comma.
    fn consume_item_separator_to_boundary(
        &mut self,
        position: &'static str,
    ) -> Result<bool, ParseError> {
        if self.eat(&TokenKind::Comma) {
            let comma_span = self.previous_span();
            if self.at_expression_list_boundary() {
                return Err(Self::item_list_trailing_comma_error(comma_span, position));
            }
            return Ok(true);
        }

        if self.at_expression_list_boundary() {
            return Ok(false);
        }

        Err(Self::item_list_missing_separator_error(
            self.current_span(),
            position,
        ))
    }

    /// Reject commas in a declaration-block field position.
    fn reject_declaration_block_comma(&mut self, position: &'static str) -> Result<(), ParseError> {
        if self.eat(&TokenKind::Comma) {
            let comma_span = self.previous_span();
            return Err(ParseError::from_id(
                DiagnosticId::DeclarationBlockComma,
                ParseErrorKind::Unexpected,
                comma_span,
            )
            .with_arg("family", "declaration_block")
            .with_arg("position", position));
        }
        Ok(())
    }

    /// Expression-category failure at the current grammar token, carrying a central [`DiagnosticId`].
    fn invalid_expression_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::ExpressionInvalid, self.current_span())
    }

    // ERROR RECOVERY

    /// Check whether a token can safely restart statement parsing after an error.
    ///
    /// This restart set is related to `parse_stmt` but is not exhaustive. It admits selected
    /// keyword-led forms and structural tokens without tracking delimiter nesting. Ordinary
    /// identifiers are never restart points, so recovery can skip valid expression statements.
    ///
    /// Keyword-led starts arrive as identifiers and are claimed through the reader surface
    /// gate. Tokenless statement keywords such as `figendum`, `variandum`, `reddet`, `exspecta`,
    /// `nota`, `mone`, and `vide` are not included; recovery may skip them too.
    fn is_recovery_boundary(&self, kind: &TokenKind) -> bool {
        if self.carried_body_depth > 0
            && matches!(kind, TokenKind::Ident(sym) if self.keyword_claim_id(*sym) == Some(KeywordId::Siste))
            && self.carried_stop_ends_statement()
        {
            return true;
        }
        if let TokenKind::Ident(sym) = kind {
            if self.keyword_claim_id(*sym) == Some(KeywordId::Spatium) && self.at_space_decl_head()
            {
                return true;
            }
            let Some(latin) = self.keyword_claim_key(*sym) else {
                // Undeclared under a pack-authoritative surface: an ordinary
                // identifier is never a statement-start boundary.
                return false;
            };
            let ident = lookup_keyword_spec(latin).and_then(|spec| spec.token_kind.clone());
            return matches!(
                ident,
                Some(
                    TokenKind::Discretio
                        | TokenKind::Fixum
                        | TokenKind::Varia
                        | TokenKind::Generis
                        | TokenKind::Functio
                        | TokenKind::Genus
                        | TokenKind::Implendum
                        | TokenKind::Ordo
                        | TokenKind::Sit
                        | TokenKind::Typus
                        | TokenKind::Schema
                        | TokenKind::Discerne
                        | TokenKind::Elige
                        | TokenKind::Fac
                        | TokenKind::Si
                        | TokenKind::Perge
                        | TokenKind::Redde
                        | TokenKind::Rumpe
                        | TokenKind::Tacet
                        | TokenKind::Ad
                        | TokenKind::Ex
                        | TokenKind::Importa
                        | TokenKind::Proba
                        | TokenKind::Probandum
                        | TokenKind::Custodi
                        | TokenKind::Itera
                        | TokenKind::Iace
                        | TokenKind::Mori
                        | TokenKind::Cede
                        | TokenKind::Adfirma
                        | TokenKind::Requirit
                        | TokenKind::Reice
                        | TokenKind::Scribe
                        | TokenKind::Incipit
                )
            );
        }
        matches!(
            kind,
            // Structural boundaries
            TokenKind::At | TokenKind::Eof | TokenKind::LBrace | TokenKind::RBrace
        )
    }

    /// Whether the current token is a restart point for this recovery mode.
    fn at_recovery_stop(&self, stop_at_rbrace: bool) -> bool {
        self.is_recovery_boundary(&self.peek().kind)
            && (stop_at_rbrace || !matches!(self.peek().kind, TokenKind::RBrace))
    }

    /// Synchronize after an error by skipping to the next statement boundary.
    ///
    /// Recovery does not consume an existing restart token. Callers that retry statement
    /// parsing must therefore have consumed the failed construct or otherwise ensure progress.
    /// Top-level recovery may consume `}` because there is no enclosing block to
    /// protect. Block recovery can stop before `}` so the caller can close the
    /// block normally and preserve the surrounding `AST` shape.
    fn synchronize(&mut self, stop_at_rbrace: bool) {
        if self.at_recovery_stop(stop_at_rbrace) {
            return;
        }

        self.advance_non_keyword();

        while !self.is_at_end() {
            if self.at_recovery_stop(stop_at_rbrace) {
                return;
            }

            self.advance_non_keyword();
        }
    }

    // IDENTIFIER PARSING

    /// GRAMMAR: `name_slot := IDENTIFIER | '?'` — `_` is not a name; it stays the
    /// type hole, the shape hole, and the pattern wildcard, which all parse in
    /// their own positions and never reach the name consumers.
    fn underscore_name_error(span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::UnderscoreNameRefused,
            ParseErrorKind::Expected,
            span,
        )
    }

    /// Consume an identifier or dedicated `Tag` token as a name.
    ///
    /// Identifier tokens keep their authored symbol and span, even when that spelling could
    /// claim a contextual keyword elsewhere. This helper does not apply a keyword-owner gate;
    /// stricter name slots use `parse_contextual_ident`. A dedicated `Tag` is interned as `tag`.
    /// A lone `_` is consumed and refused: it is a hole, not a name. Other token kinds are
    /// consumed and return `expected_identifier`.
    fn parse_ident(&mut self) -> Result<Ident, ParseError> {
        let token = self.advance_non_keyword();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) => Ok(Ident { name: sym, span }),
            TokenKind::Underscore(_) => Err(Self::underscore_name_error(span)),
            TokenKind::Tag => Ok(self.keyword_ident("tag", span)),
            _ => Err(Self::expected_issue_error(
                DiagnosticId::ExpectedIdentifier,
                span,
            )),
        }
    }

    /// Parse the required name after `functio`.
    fn parse_function_name(&mut self) -> Result<Ident, ParseError> {
        self.parse_decl_name_after_keyword(ParseErrorKind::FunctionNameAbsent)
    }

    /// Parse the required name after `genus`.
    fn parse_class_name(&mut self) -> Result<Ident, ParseError> {
        self.parse_decl_name_after_keyword(ParseErrorKind::ClassNameAbsent)
    }

    /// Consume a declaration name, using the caller's missing-name category on failure.
    ///
    /// Unlike `parse_contextual_ident`, this accepts `Ident` tokens directly; only dedicated
    /// keyword token kinds need the declaration-name owner exemption. A lone `_` is a hole,
    /// not a declaration name, and is refused.
    fn parse_decl_name_after_keyword(
        &mut self,
        missing_kind: ParseErrorKind,
    ) -> Result<Ident, ParseError> {
        let token = self.advance_non_keyword();
        let span = token.span;
        match &token.kind {
            TokenKind::Ident(sym) => Ok(Ident { name: *sym, span }),
            TokenKind::Underscore(_) => Err(Self::underscore_name_error(span)),
            TokenKind::Tag => Ok(self.keyword_ident("tag", span)),
            kind => {
                if let Some(text) = keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind) {
                    Ok(self.keyword_ident(text, span))
                } else {
                    let id = match missing_kind {
                        ParseErrorKind::ClassNameAbsent => DiagnosticId::ClassNameAbsent,
                        _ => DiagnosticId::FunctionNameAbsent,
                    };
                    Err(ParseError::from_id(id, missing_kind, span))
                }
            }
        }
    }

    /// Parse a top-level or nested declaration name.
    fn parse_decl_name(&mut self) -> Result<Ident, ParseError> {
        self.parse_contextual_ident(KeywordOwner::DeclarationName)
    }

    /// Parse a parameter, field, or `ut` alias name after the type.
    fn parse_param_name(&mut self) -> Result<Ident, ParseError> {
        self.parse_contextual_ident(KeywordOwner::ParameterName)
    }

    /// Parse a member access or method name.
    fn parse_member_ident(&mut self) -> Result<Ident, ParseError> {
        self.parse_contextual_ident(KeywordOwner::MemberIdentifier)
    }

    /// Parse an identifier allowed for the given keyword-ownership context.
    ///
    /// Keyword spellings lex as `Ident`. The owner gate decides whether that
    /// spelling may occupy this name slot; allowed names keep their surface
    /// spelling. A lone `_` is a hole, not a name, and is refused.
    fn parse_contextual_ident(&mut self, owner: KeywordOwner) -> Result<Ident, ParseError> {
        if let Some(kind) = self.current_keyword_ident()
            && keyword_allowed_as_ident(owner, &kind).is_none()
        {
            return Err(Self::expected_issue_error(
                DiagnosticId::ExpectedIdentifier,
                self.current_span(),
            ));
        }
        let token = self.advance_non_keyword();
        let span = token.span;
        match &token.kind {
            TokenKind::Ident(sym) => Ok(Ident { name: *sym, span }),
            TokenKind::Underscore(_) => Err(Self::underscore_name_error(span)),
            TokenKind::Tag if owner == KeywordOwner::DeclarationName => {
                Ok(self.keyword_ident("tag", span))
            }
            kind => {
                if let Some(text) = keyword_allowed_as_ident(owner, kind) {
                    Ok(self.keyword_ident(text, span))
                } else {
                    Err(Self::expected_issue_error(
                        DiagnosticId::ExpectedIdentifier,
                        span,
                    ))
                }
            }
        }
    }

    /// Whether the current word opens a contextual `via V` policy generic parameter.
    ///
    /// A lone `<via>` or `<via = T>` / `<via implet C>` keeps `via` as an ordinary type
    /// parameter name; any other token after `via` enters policy-parameter parsing so
    /// `<via V>` succeeds and malformed `<via 123>` diagnoses cleanly.
    fn starts_policy_generic_param(&self) -> bool {
        self.check_keyword_ident(TokenKind::Via)
            && !matches!(
                self.peek_at(1).kind,
                TokenKind::Comma | TokenKind::GtAscii | TokenKind::Eq
            )
            && !matches!(
                self.keyword_ident_at(1),
                Some(TokenKind::Implet | TokenKind::Vel)
            )
    }

    /// Whether `spelling` names the null *type* on the active surface.
    ///
    /// Both the canonical Latin `nihil` and the active reader's own type row
    /// (`none` under `en`) count, so a bare `none` in value position reaches
    /// the null-value hint instead of a type-in-value-position error.
    fn is_null_type_surface(&self, spelling: &str) -> bool {
        let is_null_type = |word: &str| {
            radix_types::BuiltinTypeHead::from_canonical_name(word)
                == Some(radix_types::BuiltinTypeHead::Primitive(
                    radix_types::Primitive::None,
                ))
        };
        is_null_type(spelling)
            || self
                .reader_type_latin_keys
                .get(spelling)
                .is_some_and(|key| is_null_type(key))
    }

    /// Record null-type surface names so later reads resolve to the binding
    /// instead of the retired null spelling.
    fn note_value_binding(&mut self, ident: &Ident) {
        let spelling = self.interner.resolve(ident.name);
        if self.is_null_type_surface(spelling) {
            self.null_type_value_bindings.insert(spelling.to_owned());
        }
    }

    /// Intern a parser-created or canonical spelling with the source span that prompted it.
    fn keyword_ident(&mut self, name: &str, span: Span) -> Ident {
        let sym = self.interner.intern(name);
        Ident { name: sym, span }
    }

    /// Intern a typed canonical keyword identity with the source span that prompted it.
    fn keyword_ident_id(&mut self, id: KeywordId, span: Span) -> Ident {
        self.keyword_ident(id.canonical_key(), span)
    }

    /// Consume an ordinary string token and return its existing symbol.
    ///
    /// Other literal families are not coerced; a mismatch is consumed and reports
    /// `expected_string_literal` at that token's span.
    fn parse_string(&mut self) -> Result<Symbol, ParseError> {
        let token = self.advance_non_keyword();
        match &token.kind {
            TokenKind::String(sym) => Ok(*sym),
            _ => Err(Self::expected_issue_error(
                DiagnosticId::ExpectedStringLiteral,
                token.span,
            )),
        }
    }
}

/// Parser fixture constructors and structured-diagnostic assertions, available only in tests.
#[cfg(test)]
#[path = "test_support.rs"]
pub mod test_support;

#[cfg(test)]
#[path = "test_support_test.rs"]
mod test_support_test;

#[cfg(test)]
#[path = "await_boundary_test.rs"]
mod await_boundary_test;

#[cfg(test)]
#[path = "comment_preservation_test.rs"]
mod comment_preservation_test;

#[cfg(test)]
#[path = "fac_omnia_test.rs"]
mod fac_omnia_test;

#[cfg(test)]
#[path = "line_start_comment_test.rs"]
mod line_start_comment_test;

#[cfg(test)]
#[path = "inline_comment_test.rs"]
mod inline_comment_test;

#[cfg(test)]
#[path = "enum_union_trivia_test.rs"]
mod enum_union_trivia_test;

#[cfg(test)]
#[path = "claim_test.rs"]
mod claim_test;

#[cfg(test)]
#[path = "call_marker_test.rs"]
mod call_marker_test;
#[cfg(test)]
#[path = "value_marker_test.rs"]
mod value_marker_test;

#[cfg(test)]
#[path = "generic_call_test.rs"]
mod generic_call_test;
#[cfg(test)]
mod shaped_conversion_test;

#[cfg(test)]
#[path = "est_type_classification_test.rs"]
mod est_type_classification_test;

#[cfg(test)]
#[path = "slot_helpers_test.rs"]
mod slot_helpers_test;

#[cfg(test)]
#[path = "allocator_surface_removed_test.rs"]
mod allocator_surface_removed_test;

#[cfg(test)]
#[path = "inheritance_removed_test.rs"]
mod inheritance_removed_test;

#[cfg(test)]
#[path = "contract_bound_test.rs"]
mod contract_bound_test;

#[cfg(test)]
#[path = "link_removed_test.rs"]
mod link_removed_test;

#[cfg(test)]
#[path = "nihil_binding_test.rs"]
mod nihil_binding_test;

#[cfg(test)]
#[path = "region_decl_test.rs"]
mod region_decl_test;

#[cfg(test)]
#[path = "static_decl_test.rs"]
mod static_decl_test;

#[cfg(test)]
#[path = "binding_words_test.rs"]
mod binding_words_test;

#[cfg(test)]
#[path = "import_target_test.rs"]
mod import_target_test;

#[cfg(test)]
#[path = "import_binding_clause_test.rs"]
mod import_binding_clause_test;

#[cfg(test)]
#[path = "nondum_function_test.rs"]
mod nondum_function_test;

#[cfg(test)]
#[path = "discerne_separator_test.rs"]
mod discerne_separator_test;

#[cfg(test)]
#[path = "module_constant_test.rs"]
mod module_constant_test;

#[cfg(test)]
#[path = "compile_time_local_test.rs"]
mod compile_time_local_test;

#[cfg(test)]
#[path = "field_modifier_test.rs"]
mod field_modifier_test;

#[cfg(test)]
#[path = "construction_spread_removed_test.rs"]
mod construction_spread_removed_test;

#[cfg(test)]
#[path = "construction_source_test.rs"]
mod construction_source_test;

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

#[cfg(test)]
#[path = "async_surface_retired_test.rs"]
mod async_surface_retired_test;
#[cfg(test)]
mod callable_purity_test;

#[cfg(test)]
#[path = "size_extent_test.rs"]
mod size_extent_test;

#[cfg(test)]
#[path = "implied_range_test.rs"]
mod implied_range_test;

#[cfg(test)]
#[path = "complex_constructor_retired_test.rs"]
mod complex_constructor_retired_test;

#[cfg(test)]
#[path = "comparison_ascii_retired_test.rs"]
mod comparison_ascii_retired_test;

#[cfg(test)]
#[path = "dot_glyph_retired_test.rs"]
mod dot_glyph_retired_test;
#[cfg(test)]
#[path = "neq_glyph_retired_test.rs"]
mod neq_glyph_retired_test;

#[cfg(test)]
#[path = "ordering_glyph_retired_test.rs"]
mod ordering_glyph_retired_test;

#[cfg(test)]
#[path = "regex_literal_test.rs"]
mod regex_literal_test;

#[cfg(test)]
#[path = "rounding_glyph_test.rs"]
mod rounding_glyph_test;

#[cfg(test)]
#[path = "math_atom_test.rs"]
mod math_atom_test;
#[cfg(test)]
#[path = "math_word_test.rs"]
mod math_word_test;
#[cfg(test)]
#[path = "radical_glyph_test.rs"]
mod radical_glyph_test;

#[cfg(test)]
#[path = "typed_zero_test.rs"]
mod typed_zero_test;

#[cfg(test)]
#[path = "itera_binder_regression_test.rs"]
mod itera_binder_regression_test;

#[cfg(test)]
#[path = "thread_directive_test.rs"]
mod thread_directive_test;

#[cfg(test)]
#[path = "schema_test.rs"]
mod schema_test;

#[cfg(test)]
#[path = "nucleum_annotation_test.rs"]
mod nucleum_annotation_test;

#[cfg(test)]
#[path = "nucleum_head_test.rs"]
mod nucleum_head_test;

#[cfg(test)]
#[path = "generic_float_param_test.rs"]
mod generic_float_param_test;

#[cfg(test)]
#[path = "generic_integer_param_test.rs"]
mod generic_integer_param_test;

#[cfg(test)]
#[path = "annotation_locale_test.rs"]
mod annotation_locale_test;

#[cfg(test)]
#[path = "annotation_line_test.rs"]
mod annotation_line_test;

#[cfg(test)]
#[path = "import_field_locale_test.rs"]
mod import_field_locale_test;

#[cfg(test)]
#[path = "comma_law_test.rs"]
mod comma_law_test;

#[cfg(test)]
#[path = "comma_law_matrix_test.rs"]
mod comma_law_matrix_test;

#[cfg(test)]
#[path = "sum_disambiguation_test.rs"]
mod sum_disambiguation_test;

#[cfg(test)]
#[path = "reducta_test.rs"]
mod reducta_test;

#[cfg(test)]
#[path = "carried_reducta_test.rs"]
mod carried_reducta_test;

#[cfg(test)]
#[path = "return_thread_test.rs"]
mod return_thread_test;
#[cfg(test)]
#[path = "scan_test.rs"]
mod scan_test;
#[cfg(test)]
#[path = "sort_test.rs"]
mod sort_test;

#[cfg(test)]
#[path = "itera_source_sort_test.rs"]
mod itera_source_sort_test;

#[cfg(test)]
#[path = "max_min_disambiguation_test.rs"]
mod max_min_disambiguation_test;

#[cfg(test)]
#[path = "infinity_literal_test.rs"]
mod infinity_literal_test;

#[cfg(test)]
#[path = "lt_divert_regression_test.rs"]
mod lt_divert_regression_test;

#[cfg(test)]
#[path = "inclusion_glyph_test.rs"]
mod inclusion_glyph_test;
#[cfg(test)]
#[path = "membership_glyph_test.rs"]
mod membership_glyph_test;

#[cfg(test)]
#[path = "membership_retired_test.rs"]
mod membership_retired_test;

#[cfg(test)]
#[path = "range_keyword_retired_test.rs"]
mod range_keyword_retired_test;

#[cfg(test)]
#[path = "union_commune_test.rs"]
mod union_commune_test;

#[cfg(test)]
#[path = "union_conversion_test.rs"]
mod union_conversion_test;

#[cfg(test)]
#[path = "ad_annotation_test.rs"]
mod ad_annotation_test;

#[cfg(test)]
#[path = "non_trivia_index_test.rs"]
mod non_trivia_index_test;

#[cfg(test)]
#[path = "nesting_budget_test.rs"]
mod nesting_budget_test;

#[cfg(test)]
#[path = "nested_declaration_test.rs"]
mod nested_declaration_test;

#[cfg(test)]
#[path = "conditional_glyph_test.rs"]
mod conditional_glyph_test;

#[cfg(test)]
#[path = "ternary_removed_test.rs"]
mod ternary_removed_test;

#[cfg(test)]
#[path = "sum_type_data_only_test.rs"]
mod sum_type_data_only_test;

#[cfg(test)]
#[path = "format_operator_test.rs"]
mod format_operator_test;

#[cfg(test)]
#[path = "insere_test.rs"]
mod insere_test;
#[cfg(test)]
#[path = "praefixum_test.rs"]
mod praefixum_test;

#[cfg(test)]
#[path = "numeric_wrapper_retired_test.rs"]
mod numeric_wrapper_retired_test;

#[cfg(test)]
#[path = "via_hint_test.rs"]
mod via_hint_test;

#[cfg(test)]
#[path = "big_integer_literal_test.rs"]
mod big_integer_literal_test;

#[cfg(test)]
#[path = "selective_import_type_pattern_test.rs"]
mod selective_import_type_pattern_test;

#[cfg(test)]
#[path = "latin_type_seal_test.rs"]
mod latin_type_seal_test;

#[cfg(test)]
#[path = "expected_issue_test.rs"]
mod expected_issue_test;

#[cfg(test)]
#[path = "emitted_issue_rows_test.rs"]
mod emitted_issue_rows_test;

#[cfg(test)]
#[path = "range_argument_test.rs"]
mod range_argument_test;

#[cfg(test)]
#[path = "conversio_binary_operator_test.rs"]
mod conversio_binary_operator_test;

#[cfg(test)]
#[path = "name_hole_test.rs"]
mod name_hole_test;

#[cfg(test)]
#[path = "words_test.rs"]
mod words_test;

#[cfg(test)]
#[path = "pages_test.rs"]
mod pages_test;

#[cfg(test)]
#[path = "underscore_name_test.rs"]
mod underscore_name_test;

#[cfg(test)]
#[path = "map_test.rs"]
mod map_test;

#[cfg(test)]
#[path = "ascii_habit_test.rs"]
mod ascii_habit_test;
#[cfg(test)]
mod optional_parameter_retired_test;

#[cfg(test)]
mod three_shape_test;

#[cfg(test)]
#[path = "describe_placement_test.rs"]
mod describe_placement_test;

#[cfg(test)]
#[path = "space_decl_test.rs"]
mod space_decl_test;

#[cfg(test)]
mod assoc_size_projection_test;

#[cfg(test)]
mod tacet_literal_test;

#[cfg(test)]
mod open_route_test;
