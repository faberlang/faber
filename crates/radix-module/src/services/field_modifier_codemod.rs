//! Byte-preserving insertion of explicit writable modifiers on class fields.
//!
//! Given a whole source document and its reader pack, locate unmarked fields
//! of top-level `genus` declarations and insert the pack's `varia` spelling.
//! Frontmatter, comments, and every existing byte are retained; union/variant
//! payloads and nested declarations are outside this traversal. HIR re-emission
//! is deliberately avoided because it can normalize layout and authored forms.
//!
//! The parser may recover the missing-modifier error being repaired, but all
//! other lex/parse errors refuse the rewrite. Re-parsing checks that no visited
//! field remains unmarked; this is not semantic analysis or a proof of runtime
//! equivalence. Parser spans supply UTF-8 byte insertion boundaries in the
//! peeled body; only the frontmatter byte offset translates them back to the
//! document. The service returns owned text or an error and never writes a
//! file; callers own persistence and locale selection.

use crate::lexer::{self, TokenKind};
use crate::locale::{KeywordSurface, LocalePack};
use crate::parser;
use crate::syntax::{ClassMemberKind, StmtKind};

/// Result of migrating one source document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldModifierCodemod {
    /// The rewritten document (the input unchanged when nothing was inserted).
    pub source: String,
    /// Number of inserted `varia` keywords; zero means the document was unchanged.
    pub inserted: usize,
}

/// Insert `pack`'s `varia` spelling before every unmarked `genus` field.
///
/// `source` is a whole document (optional frontmatter included); `pack` is
/// the file's reader pack, supplied by the caller rather than loaded from its
/// frontmatter. Bodyless functions are accepted, as are recoverable
/// `field_modifier_missing` parse errors; other lex/parse failures are refused.
/// Only fields in top-level classes are visited. Existing modifiers are kept,
/// and annotations stay before the insertion. The rewrite is re-parsed to
/// verify that no visited field remains unmarked. Zero insertions returns an
/// owned copy of the original document without a second parse. With the same
/// pack, a successful rewritten document is a no-op on a subsequent call. The
/// inserted text is exactly the keyword surface plus one ASCII space; missing
/// localized surfaces fall back to Latin through `KeywordSurface`, not pack loading.
///
/// # Errors
///
/// Returns a message when frontmatter splitting fails (including an oversized
/// body-start offset), the body does not lex or parse under the exceptions above,
/// a field has no first token, or the rewritten body fails parsing or still
/// contains an unmarked visited field. Frontmatter TOML is retained without
/// validation. On failure no partial
/// rewritten document is returned and no file is changed.
pub fn insert_field_modifiers(pack: &LocalePack, source: &str) -> Result<FieldModifierCodemod, String> {
    let split = crate::driver::split_frontmatter(source).map_err(|error| format!("invalid frontmatter: {error}"))?;
    let body_offset = split.body_byte_offset as usize;
    let body = split.body;
    let offsets = unmarked_field_offsets(pack, body)?;
    if offsets.is_empty() {
        return Ok(FieldModifierCodemod { source: source.to_owned(), inserted: 0 });
    }

    let word = KeywordSurface::new(pack).keyword(TokenKind::Varia);
    let mut rewritten = String::with_capacity(source.len() + offsets.len() * (word.len() + 1));
    let mut cursor = 0usize;
    // Ascending body offsets let us copy untouched slices from the original;
    // insertion lengths never shift the coordinates used by later insertions.
    for offset in &offsets {
        let at = body_offset + offset;
        rewritten.push_str(&source[cursor..at]);
        rewritten.push_str(word);
        rewritten.push(' ');
        cursor = at;
    }
    rewritten.push_str(&source[cursor..]);

    // No insertion touches frontmatter, so its byte length is still the body
    // origin, and the program grew by exactly the inserted bytes. Re-scan fresh
    // spans instead of adjusting the original offsets.
    let body_end = body_offset + body.len() + (rewritten.len() - source.len());
    let remaining = unmarked_field_offsets(pack, &rewritten[body_offset..body_end])
        .map_err(|message| format!("rewrite did not re-parse: {message}"))?;
    if !remaining.is_empty() {
        return Err(format!("rewrite left {} unmarked field(s)", remaining.len()));
    }
    Ok(FieldModifierCodemod { source: rewritten, inserted: offsets.len() })
}

/// Find ascending body-relative byte offsets for unmarked top-level class fields.
///
/// Missing-modifier errors are expected recovery input. Any other parse error,
/// missing AST, lexical error, or missing field token makes rewriting unsafe.
/// The parser and token stream come from one lex result, so their spans share
/// the same body origin; no source positions are inferred from rendered text.
fn unmarked_field_offsets(pack: &LocalePack, body: &str) -> Result<Vec<usize>, String> {
    let lexed = lexer::lex_with_locale_pack(body, pack);
    if !lexed.success() {
        return Err(format!("source does not lex ({} error(s))", lexed.errors.len()));
    }
    // Bodyless declarations (`@ externa`, contracts) are legal in packages;
    // the codemod parses leniently and only reads field spans.
    let token_starts: Vec<u32> = lexed
        .tokens
        .iter()
        .filter(|token| !token.kind.is_trivia())
        .map(|token| token.span.start)
        .collect();
    let parsed = parser::parse_with_options(
        lexed,
        parser::ParseOptions { allow_bodyless_functions: true, ..parser::ParseOptions::default() },
    );
    // An unmarked field is itself a recoverable parse error; it is
    // exactly what this codemod repairs, so only other errors refuse the file.
    let mut blocking = parsed
        .errors
        .iter()
        .filter(|err| !is_missing_field_modifier(err))
        .peekable();
    if blocking.peek().is_some() || parsed.program.is_none() {
        let blocking: Vec<_> = blocking.collect();
        let first = blocking
            .first()
            .map(|err| format!("{:?}", err.kind))
            .unwrap_or_default();
        return Err(format!("source does not parse ({} error(s), first {first})", blocking.len()));
    }
    let program = parsed
        .program
        .ok_or_else(|| "parser returned no program".to_owned())?;

    let mut offsets = Vec::new();
    for statement in &program.statements {
        let StmtKind::Class(class) = &statement.kind else {
            continue;
        };
        for member in &class.members {
            let ClassMemberKind::Field(field) = &member.kind else {
                continue;
            };
            if field.modifier.is_some() {
                continue;
            }
            // The field's first token follows its annotations (if any).
            let floor = member
                .annotations
                .iter()
                .map(|annotation| annotation.span.end)
                .max()
                .unwrap_or(member.span.start);
            let first = token_starts
                .iter()
                .find(|&&start| start >= floor)
                .ok_or_else(|| "field has no first token".to_owned())?;
            offsets.push(*first as usize);
        }
    }
    offsets.sort_unstable();
    Ok(offsets)
}

/// Recognize the one recoverable parse issue that this migration repairs.
fn is_missing_field_modifier(error: &parser::ParseError) -> bool {
    error
        .args
        .iter()
        .any(|arg| arg.name == "issue" && arg.value == "field_modifier_missing")
}

#[cfg(test)]
#[path = "field_modifier_codemod_test.rs"]
mod tests;
