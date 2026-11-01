//! In-memory source fixtures and structured diagnostic assertions for parser tests.
//!
//! Available only with `cfg(test)`. Source wrappers lex a file body without frontmatter,
//! then call the ordinary parser with default options. The `_la` wrappers exercise a
//! minimal Latin keyword pack rather than the packless route. Each result retains its
//! interner, diagnostics, and any recovered syntax; lexical failure can leave no tree.
//!
//! Assertions match kinds and named arguments, not localized prose, and panic on unmet
//! expectations. Span helpers use byte offsets. No helper reads files, launches processes,
//! or performs semantic analysis: clean parsing proves syntax only. See `lib.rs` for the
//! phase boundary and sibling test modules for the syntax each fixture pins.

use super::{ParseError, ParseErrorKind, ParseResult, parse};
use radix_diagnostics::DiagnosticArg;
use radix_lexer::Span;
use radix_lexer::{KeywordPack, Symbol, TokenKind, lex, lex_with_locale_pack, lookup_keyword_spec};

/// Construct the half-open source byte range `start..end` for a hand-built fixture.
///
/// The caller must supply ordered offsets into the intended source. Source bounds and
/// UTF-8 boundaries are not checked.
///
/// # Panics
///
/// Panics if `start > end` when debug assertions are enabled; release builds do not check it.
#[must_use]
pub fn test_span_between(start: u32, end: u32) -> Span {
    Span::new(start, end)
}

/// Whether no argument is named `legacy_message`; an empty argument list passes.
///
/// Values and other names are ignored. This checks transport structure, not renderability.
#[must_use]
pub fn args_have_no_legacy_message(args: &[DiagnosticArg]) -> bool {
    !args.iter().any(|arg| arg.name == "legacy_message")
}

/// Require `args` to omit `legacy_message`; `context` identifies the fixture on failure.
///
/// # Panics
///
/// Panics if any argument has that name, regardless of its value.
pub fn assert_args_have_no_legacy_message(args: &[DiagnosticArg], context: &str) {
    assert!(
        args_have_no_legacy_message(args),
        "{context}: args must not carry legacy_message"
    );
}

/// Minimal keyword-only Latin pack for exercising the pack-aware lexer route.
///
/// Maps registry words with token identities plus ownership and scan aliases. It supplies
/// no type rows, reverse spellings, or suggestions; this is not a full reader-locale pack.
struct LatinTestPack;

impl KeywordPack for LatinTestPack {
    /// Select registry-direct Latin keyword claiming in the parser.
    fn pack_id(&self) -> &'static str {
        "la"
    }

    /// Leave words as identifiers; Latin-key metadata supplies contextual identity.
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    /// Prefer fixture aliases, then registry entries with a token identity.
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        const ALIASES: [(&str, &str); 7] = [
            ("penes", "own"),
            ("exemplum", "copy"),
            ("scan", "scan"),
            ("total", "scan_total"),
            ("inclusive", "scan_inclusive"),
            ("exclusive", "scan_exclusive"),
            ("order", "scan_order"),
        ];
        if let Some(latin_key) = ALIASES
            .iter()
            .find_map(|(alias, latin_key)| (*alias == text).then_some(*latin_key))
        {
            return Some(latin_key);
        }
        lookup_keyword_spec(text)
            .filter(|spec| spec.token_kind.is_some())
            .map(|spec| spec.text)
    }

    /// Keep spelling suggestions out of these syntax-focused fixtures.
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

/// Keep pack-aware lexing and ordinary parsing on the same source and interner.
fn parse_program_with_pack(source: &str, pack: &dyn KeywordPack) -> ParseResult {
    parse(lex_with_locale_pack(source, pack))
}

/// Lex and parse a source body using the packless canonical Latin surface.
///
/// Returns the unmodified phase result: inspect `errors`, `program`, or `success()`.
/// Recovered syntax may coexist with diagnostics; lexical errors prevent tree construction.
/// The returned interner is the symbol table required by this result's syntax.
#[must_use]
pub fn parse_program(source: &str) -> ParseResult {
    parse(lex(source))
}

/// Parse through the minimal Latin keyword pack, retaining raw syntax and diagnostics.
///
/// Like `parse_program`, this does not assert success. The pack additionally recognizes
/// ownership and scan aliases used by fixtures, but supplies no type rows.
#[must_use]
pub fn parse_program_la(source: &str) -> ParseResult {
    parse_program_with_pack(source, &LatinTestPack)
}

/// Require only retired ASCII comparison diagnostics, with at least one present.
///
/// For fixtures exercising the `<` / `>` generics-versus-comparison split. Returns the
/// original result without filtering diagnostics or independently requiring a tree.
///
/// # Panics
///
/// Panics if there are no errors or any error lacks `issue = comparison_ascii_retired`.
#[must_use]
pub fn parse_recovering_ascii_comparison(source: &str) -> ParseResult {
    require_recovering_ascii_comparison(parse_program(source))
}

/// Apply `parse_recovering_ascii_comparison`'s diagnostic contract using the Latin pack.
///
/// # Panics
///
/// Panics if there are no errors or any error lacks `issue = comparison_ascii_retired`.
#[must_use]
pub fn parse_recovering_ascii_comparison_la(source: &str) -> ParseResult {
    require_recovering_ascii_comparison(parse_program_la(source))
}

/// Preserve recovery output while refusing unrelated failures that could mask the fixture.
fn require_recovering_ascii_comparison(result: ParseResult) -> ParseResult {
    assert!(
        !result.errors.is_empty()
            && result
                .errors
                .iter()
                .all(|err| has_arg(err, "issue", "comparison_ascii_retired")),
        "expected only comparison_ascii_retired errors, got: {:?}",
        result.errors
    );
    result
}

/// Require packless parsing to produce a tree and no diagnostics, then return the result.
///
/// The tree remains untyped; this is not a semantic or execution check.
///
/// # Panics
///
/// Panics if any lexical or parse error is collected, or if `program` is absent.
#[must_use]
pub fn parse_ok(source: &str) -> ParseResult {
    require_parse_success(parse_program(source))
}

/// Require clean parsing through the Latin keyword pack, as `parse_ok` does packlessly.
///
/// # Panics
///
/// Panics if diagnostics are collected or no tree is produced.
#[must_use]
pub fn parse_ok_la(source: &str) -> ParseResult {
    require_parse_success(parse_program_la(source))
}

/// Use the phase success predicate so an absent tree cannot pass as an empty error list.
fn require_parse_success(result: ParseResult) -> ParseResult {
    assert!(
        result.success(),
        "expected parse success, got errors: {:?}",
        result
            .errors
            .iter()
            .map(|err| format!("{err:?}"))
            .collect::<Vec<_>>()
    );
    result
}

/// Borrow a symbol's spelling from the interner returned by its parse.
///
/// `symbol` must belong to `result.interner`; a same-numbered symbol from another parse
/// can silently resolve to the wrong string. The returned borrow is tied to `result`.
///
/// # Panics
///
/// Panics if the symbol index is outside this interner.
#[must_use]
pub fn symbol_name(result: &ParseResult, symbol: Symbol) -> &str {
    result.interner.resolve(symbol)
}

/// Return the byte span of the first exact, case-sensitive occurrence of `needle`.
///
/// An empty needle yields `0..0`; repeated substrings select the first one. The range
/// excludes the byte immediately after the match.
///
/// # Panics
///
/// Panics if `needle` is absent or its offset or byte length does not fit `u32`.
/// The caller must also keep the match's end within `u32`; addition can overflow otherwise.
#[must_use]
pub fn span_for(source: &str, needle: &str) -> Span {
    let start = u32::try_from(source.find(needle).expect("needle in source"))
        .expect("test fixture byte offset fits u32");
    test_span_between(
        start,
        start + u32::try_from(needle.len()).expect("test fixture byte length fits u32"),
    )
}

/// Predicate for one structured parse diagnostic, independent of rendered wording.
///
/// These are partial matches: unrelated arguments and other diagnostics are allowed.
/// `Args` requires all pairs on the same diagnostic, not distributed over the result.
#[derive(Clone, Copy)]
pub enum ParseExpectation {
    /// Match the diagnostic category exactly; ignore arguments and span.
    Kind(ParseErrorKind),
    /// Match at least one argument with this exact name and value.
    Arg {
        /// Case-sensitive argument key.
        name: &'static str,
        /// Complete argument value, not a substring.
        value: &'static str,
    },
    /// Require every pair; an empty slice matches any single diagnostic.
    Args(&'static [(&'static str, &'static str)]),
    /// Match an argument by exact name and the start of its value.
    ArgPrefix {
        /// Case-sensitive argument key.
        name: &'static str,
        /// Required value prefix; empty matches any value with the given name.
        prefix: &'static str,
    },
    /// Shorthand for an exact argument match with the name `issue`.
    Issue(&'static str),
}

/// Require at least one packless parse diagnostic matching `expected`.
///
/// Other errors are permitted. Tree presence, error count, spans, and semantics are unchecked.
///
/// # Panics
///
/// Panics if no collected diagnostic matches the expectation.
pub fn assert_parse_error_matches(source: &str, expected: ParseExpectation) {
    assert_result_has_matching_error(&parse_program(source), expected);
}

/// Apply `assert_parse_error_matches`'s predicate through the Latin keyword pack.
///
/// # Panics
///
/// Panics if no collected diagnostic matches `expected`.
pub fn assert_parse_error_matches_la(source: &str, expected: ParseExpectation) {
    assert_result_has_matching_error(&parse_program_la(source), expected);
}

/// Search whole diagnostics so multi-argument predicates cannot combine different errors.
fn assert_result_has_matching_error(result: &ParseResult, expected: ParseExpectation) {
    assert!(
        result
            .errors
            .iter()
            .any(|err| parse_error_matches_expected(err, expected)),
        "expected structured parse error, got {:?}",
        result.errors
    );
}

/// Require a packless parse diagnostic with an exact `issue` argument.
///
/// Additional diagnostics and arguments are allowed; spans and tree presence are unchecked.
///
/// # Panics
///
/// Panics if no diagnostic contains `issue` with the requested value.
pub fn assert_parse_error_issue(source: &str, issue: &str) {
    assert_result_has_issue(&parse_program(source), issue);
}

/// Apply `assert_parse_error_issue`'s exact issue check through the Latin keyword pack.
///
/// # Panics
///
/// Panics if no diagnostic contains the requested `issue` argument.
pub fn assert_parse_error_issue_la(source: &str, issue: &str) {
    assert_result_has_issue(&parse_program_la(source), issue);
}

/// Assert stable issue identity, allowing diagnostic order and other arguments to vary.
fn assert_result_has_issue(result: &ParseResult, issue: &str) {
    assert!(
        result.errors.iter().any(|err| has_arg(err, "issue", issue)),
        "expected parse error issue {issue:?}, got {:?}",
        result.errors
    );
}

/// Require one parse diagnostic to omit the legacy prose argument.
///
/// Empty arguments pass; this does not establish the presence of a structured issue.
///
/// # Panics
///
/// Panics if `err.args` contains an argument named `legacy_message`.
pub fn assert_parse_error_has_no_legacy_message(err: &ParseError) {
    assert_args_have_no_legacy_message(
        &err.args,
        "migrated diagnostic should not choose prose at emit site",
    );
}

/// Test one diagnostic against a partial structured expectation.
///
/// Ignores spans and arguments not requested by `expected`. Empty `Args` returns true even
/// with no arguments; an empty `ArgPrefix` prefix matches any value with the requested name.
#[must_use]
pub fn parse_error_matches_expected(err: &ParseError, expected: ParseExpectation) -> bool {
    match expected {
        ParseExpectation::Kind(kind) => err.kind == kind,
        ParseExpectation::Arg { name, value } => has_arg(err, name, value),
        ParseExpectation::Args(args) => args.iter().all(|(name, value)| has_arg(err, name, value)),
        ParseExpectation::ArgPrefix { name, prefix } => err
            .args
            .iter()
            .any(|arg| arg.name == name && arg.value.starts_with(prefix)),
        ParseExpectation::Issue(issue) => has_arg(err, "issue", issue),
    }
}

/// Whether `err` has any argument with this exact case-sensitive name and value.
///
/// An empty argument list returns false. Duplicate keys are allowed: any matching pair suffices.
#[must_use]
pub fn has_arg(err: &ParseError, name: &str, value: &str) -> bool {
    err.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

#[cfg(test)]
mod latin_test_pack_tests {
    use super::{parse_ok_la, parse_program, parse_program_la};

    #[test]
    fn latin_test_pack_parses_incipit() {
        // Pin keyword claiming, not semantic entry validity.
        let result = parse_ok_la("incipit { }");
        assert!(result.success());
    }

    #[test]
    fn latin_test_pack_matches_packless_surface() {
        // Count agreement alone does not establish syntax-tree equivalence.
        let source = "generis numerus LIMES = 4 * 1024";
        assert_eq!(
            parse_program_la(source).errors.len(),
            parse_program(source).errors.len()
        );
    }
}
