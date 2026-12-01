//! Byte-preserving migration of legacy `fac all` / `fac omnia` modifiers to `batch` / `gregatim`.
//!
//! The body is lexed and parsed with its reader locale before any edits are selected. Only tokens
//! immediately following a parsed `fac` keyword and carrying the legacy `omnia` identity are
//! replaced, using lexer spans; comments, strings, identifiers, reductions, imports, and all other
//! source bytes remain untouched. The source is reparsed after rewriting, and the service never
//! writes files.

use crate::lexer::{self, Token, TokenKind};
use crate::locale::{KeywordSurface, LocalePack};
use crate::parser;

/// Result of migrating one source document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FacBatchCodemod {
    /// The rewritten document (the input unchanged when no legacy modifier was found).
    pub source: String,
    /// Number of legacy modifier tokens replaced.
    pub rewritten: usize,
}

/// Replace only legacy `fac` modifier tokens with the reader pack's `batch` spelling.
///
/// `source` is a whole document (optional frontmatter included); `pack` is its resolved reader
/// locale. Lexical and structural parse errors refuse the complete rewrite; name-level locale
/// hints with preserved identifier syntax do not. The parsed body is used to identify keyword
/// identities, and the authored token spans—not text searching or HIR emission—
/// determine the bytes replaced. A successful output is idempotent with the same reader pack.
///
/// # Errors
///
/// Returns a message for malformed frontmatter, lexical or parse failures, or a rewritten body
/// that fails to parse or still contains a legacy modifier.
pub fn rewrite_fac_batch_modifiers(pack: &LocalePack, source: &str) -> Result<FacBatchCodemod, String> {
    let split = crate::driver::split_frontmatter(source).map_err(|error| format!("invalid frontmatter: {error}"))?;
    let body_offset = split.body_byte_offset as usize;
    let body = split.body;
    let offsets = legacy_modifier_offsets(pack, body)?;
    if offsets.is_empty() {
        return Ok(FacBatchCodemod { source: source.to_owned(), rewritten: 0 });
    }

    let replacement = KeywordSurface::new(pack).keyword(TokenKind::Gregatim);
    let mut rewritten = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for span in &offsets {
        let start = body_offset + span.start as usize;
        let end = body_offset + span.end as usize;
        rewritten.push_str(&source[cursor..start]);
        rewritten.push_str(replacement);
        cursor = end;
    }
    rewritten.push_str(&source[cursor..]);

    let remaining = legacy_modifier_offsets(pack, &rewritten[body_offset..])
        .map_err(|message| format!("rewrite did not re-parse: {message}"))?;
    if !remaining.is_empty() {
        return Err(format!("rewrite left {} legacy fac modifier(s)", remaining.len()));
    }
    Ok(FacBatchCodemod { source: rewritten, rewritten: offsets.len() })
}

/// Find legacy modifier-token spans after a successful parse, using reader keyword identities.
///
/// The lexer records normalized source spellings and their locale-pack identities. This scan
/// pairs a `fac` identity with its next non-trivia token only after the complete source has parsed;
/// the returned span is the modifier token itself. No source substring is searched for keywords.
fn legacy_modifier_offsets(pack: &LocalePack, body: &str) -> Result<Vec<crate::lexer::Span>, String> {
    let lexed = lexer::lex_with_locale_pack(body, pack);
    if !lexed.success() {
        return Err(format!("source does not lex ({} error(s))", lexed.errors.len()));
    }
    let tokens: Vec<Token> = lexed.tokens.clone();
    let identities = lexed.reader_keyword_latin_keys.clone();
    let parsed = parser::parse_with_options(
        lexed,
        parser::ParseOptions { allow_bodyless_functions: true, ..parser::ParseOptions::default() },
    );
    // This is a structural, byte-preserving rewrite, not a name/locale admission check.
    // A foreign keyword hint retains the original identifier syntax, so it must not
    // prevent an unrelated `do all` migration. Genuine syntax errors still refuse.
    let has_syntax_errors = parsed.errors.iter().any(|error| {
        let is_keyword_hint = error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "wrong_locale_keyword");
        let syntax_preserved = error
            .args
            .iter()
            .any(|arg| arg.name == "recovery" && arg.value == "identifier");
        !is_keyword_hint || !syntax_preserved
    });
    if has_syntax_errors || parsed.program.is_none() {
        return Err(format!("source does not parse ({} error(s))", parsed.errors.len()));
    }

    let keyword = |token: &Token| match &token.kind {
        TokenKind::Ident(symbol) => identities
            .get(parsed.interner.resolve(*symbol))
            .map(String::as_str),
        _ => None,
    };
    let mut offsets = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if keyword(token) != Some("fac") {
            continue;
        }
        let Some(modifier) = tokens[index + 1..]
            .iter()
            .find(|token| !token.kind.is_trivia())
        else {
            continue;
        };
        if keyword(modifier) == Some("omnia") {
            offsets.push(modifier.span);
        }
    }
    offsets.sort_by_key(|span| span.start);
    Ok(offsets)
}

#[cfg(test)]
#[path = "fac_batch_codemod_test.rs"]
mod tests;
