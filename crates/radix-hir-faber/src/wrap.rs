//! Optional lexical line wrapping after canonical Faber source emission.
//!
//! [`wrap_faber_source`] consumes an emitted body and its reader locale, not HIR or presentation
//! tables. Canonical emission remains width-unlimited; callers opt into this separate text pass.
//! It lexes once, borrows token text from byte spans, and replaces selected existing inter-token
//! spaces/tabs with LF plus the original indentation and four spaces. Non-newline token text and
//! order stay unchanged, as do comment payloads and gaps not selected for a break.
//!
//! A matching locale pack and canonical, frontmatter-free body are caller obligations. This is not
//! a parser or semantic validator. The product formatter in `faber`'s `commands::format` validates
//! changed output by re-emission before returning a replacement document; this helper does not.
//! Zero width or lexical errors return an owned copy of the original text, without diagnostics.
//! Other work is local allocation only: no files, processes, or shared state are involved.
//!
//! Newlines are normally trivia, but some parser productions are line-sensitive. The break filter
//! conservatively protects the following positions, using canonical keyword identities even for
//! localized text:
//!
//! - whole lines starting with `@`, because unbraced annotations end at a newline;
//! - whole lines containing `columna`, because schema columns are newline-separated;
//! - before `si` (guard), before `ex` (copy-with-changes rather than extraction), and before/after
//!   `via` (conversion hint), whose parser interpretations depend on staying on the same line;
//! - after `redde`, because its value must begin on the return's line;
//! - after a math prefix word (`sin x`), whose operand must stay on its line;
//! - after commas outside brackets or at an active statement-list depth, where a newline can end
//!   a print/extraction list; nested call/collection commas remain eligible;
//! - within the first three tokens of each original source line, keeping declaration heads intact;
//! - before regex bodies, closing brackets/braces, or opening braces, avoiding detached literal
//!   bodies and stranded delimiters.
//!
//! Width uses `unicode-width` display columns, including indentation, rather than byte or character
//! counts; canonical space indentation avoids terminal-specific tab stops. It is a goal, not a
//! bound: indivisible tokens, multiline tokens, and spans with no permitted break can overflow.
//! This conservative filter is not a proof that arbitrary lexically valid input preserves meaning.

use radix_lexer::{
    KeywordPack, KeywordSurfaceMode, LexResult, Token, TokenKind, lex, lex_with_locale_pack,
};
use unicode_width::UnicodeWidthStr;

/// Spaces appended to the original line's indentation, not cumulatively to each continuation.
const CONTINUATION_INDENT: usize = 4;

/// Leading tokens of each original line kept together to avoid splitting declaration heads.
const HEAD_TOKENS: usize = 3;

/// Return an owned, optionally wrapped canonical Faber body without frontmatter.
///
/// `source` should be the emitter's canonical text, with LF line endings and space indentation.
/// `pack` must match its reader locale; `None` uses the lexer's canonical Latin surface, not locale
/// detection. A mismatched pack is not separately diagnosed. `width` is a display-column goal,
/// indentation included; protected spans and indivisible tokens may exceed it.
///
/// Only eligible horizontal-whitespace gaps become LF plus continuation indentation. Non-newline
/// tokens retain exact text and order. Original line endings and unselected gaps are copied; inserted
/// breaks always use LF. This pass does not infer or reconstruct frontmatter.
///
/// Width zero bypasses lexing. Lexical errors return `source` byte-for-byte as an owned string;
/// neither case reports a diagnostic or signals an error. Successful lexing does not prove syntax
/// validity or semantic preservation: callers requiring that guarantee must validate changed output,
/// as the product formatter does. No I/O is performed.
#[must_use]
pub fn wrap_faber_source(source: &str, width: usize, pack: Option<&dyn KeywordPack>) -> String {
    if width == 0 {
        return source.to_owned();
    }
    let lexed = match pack {
        Some(pack) => lex_with_locale_pack(source, pack),
        None => lex(source),
    };
    if !lexed.success() {
        return source.to_owned();
    }
    Wrapper::new(source, &lexed, width).run()
}

/// A verbatim token and its preceding gap within one original source line.
/// Token text is never rewritten; only a gap marked breakable may be replaced during row assembly.
struct Piece<'a> {
    /// Source gap since the preceding token, or indentation for the first token on the line.
    gap: &'a str,
    /// The token's exact source text.
    text: &'a str,
    /// Whether the gap before this piece may become a line break.
    breakable: bool,
    /// Whether the previous token is a comma (the preferred place to break).
    after_comma: bool,
}

/// One wrapping pass over matching source text and lexer spans.
/// All byte slices must come from the same `source`; constructing this only after clean lexing
/// supplies in-bounds UTF-8 token boundaries. Output is built in source order without re-lexing.
struct Wrapper<'a> {
    /// Original body, retained as the authority for token and gap bytes.
    source: &'a str,
    /// Tokens, interner, and reader-keyword identities from lexing this exact body.
    lexed: &'a LexResult,
    /// Requested display-column goal; protected rows may exceed it.
    width: usize,
    /// Accumulated replacement body, including copied trivia gaps.
    out: String,
}

/// Lexical bracket depth carried across original lines, with line-local statement-list state.
/// This is deliberately not a delimiter stack or parser: mismatched brackets are not diagnosed.
#[derive(Default)]
struct Nesting {
    /// Count of open grouping/optional-call/index delimiters and braces; unmatched closes saturate.
    depth: usize,
    /// Depth of the most recently seen print/extraction list opener on this source line.
    /// `None` means no active list; reset at every original line and when closing past its depth.
    list_depth: Option<usize>,
}

impl<'a> Wrapper<'a> {
    /// Borrow a clean lexer result for this exact source and reserve a modest output-growth margin.
    /// Span coherence is a construction invariant, not checked again by the slicing code.
    fn new(source: &'a str, lexed: &'a LexResult, width: usize) -> Self {
        Self {
            source,
            lexed,
            width,
            out: String::with_capacity(source.len() + source.len() / 8),
        }
    }

    /// Wrap token-bearing original lines and copy all other bytes through a monotonic cursor.
    /// EOF is excluded; explicit newline tokens delimit batches but their bytes remain in the gaps.
    /// Empty/comment-only bodies and trailing trivia therefore need no separate reconstruction.
    fn run(mut self) -> String {
        let tokens: Vec<&Token> = self
            .lexed
            .tokens
            .iter()
            .filter(|token| token.kind != TokenKind::Eof)
            .collect();
        let mut nesting = Nesting::default();
        let mut cursor = 0usize;
        let mut index = 0usize;
        while index < tokens.len() {
            // Keep lexer newline boundaries rather than splitting the raw text: a multiline
            // literal contains physical newlines that must remain inside one indivisible token.
            let line_end = tokens[index..]
                .iter()
                .position(|token| token.kind == TokenKind::Newline)
                .map_or(tokens.len(), |offset| index + offset);
            let line = &tokens[index..line_end];
            // Leave line endings and blank-line trivia in the cursor gap, so reconstructing rows
            // cannot normalize or discard them. Only this line's own indentation belongs to rows.
            if let Some(first) = line.first() {
                let first_start = first.span.start as usize;
                let line_start = self.source[..first_start]
                    .rfind('\n')
                    .map_or(0, |newline| newline + 1)
                    .max(cursor);
                self.out.push_str(&self.source[cursor..line_start]);
                self.wrap_line(line, &mut nesting);
                cursor = line.last().map_or(cursor, |last| last.span.end as usize);
            }
            index = line_end + 1;
        }
        self.out.push_str(&self.source[cursor..]);
        self.out
    }

    /// Recover the canonical identity used by the reader's keyword policy, if available.
    /// Pack-authoritative identifiers use only the lexer's identity map; an unmapped word returns
    /// `None` rather than being guessed from its spelling. Registry-direct input uses identifier
    /// text, including ordinary names, so the line-protection heuristic can overprotect them.
    /// Non-identifier keyword tokens use the registry spelling; other token kinds return `None`.
    fn keyword_id(&self, token: &Token) -> Option<radix_lexer::KeywordId> {
        match token.kind {
            TokenKind::Ident(symbol) => {
                let text = self.lexed.interner.resolve(symbol);
                if let Some(key) = self.lexed.reader_keyword_latin_keys.get(text) {
                    return radix_lexer::KeywordId::from_canonical_key(key);
                }
                match self.lexed.keyword_surface {
                    KeywordSurfaceMode::RegistryDirect => {
                        radix_lexer::KeywordId::from_canonical_key(text)
                    }
                    KeywordSurfaceMode::PackAuthoritative => None,
                }
            }
            ref kind => radix_lexer::KeywordId::from_token_kind(kind),
        }
    }

    /// Whether `token` spells a math prefix word (`sin x`), which reads its operand from the
    /// same line. The word is contextual, so an ordinary name spelled the same is protected too.
    fn is_math_prefix_word(&self, token: &Token) -> bool {
        let TokenKind::Ident(symbol) = token.kind else {
            return false;
        };
        self.lexed
            .reader_math_prefix_keys
            .contains_key(self.lexed.interner.resolve(symbol))
    }

    /// Mark eligible gaps while advancing lexical nesting through every token of the original line.
    /// Empty input yields no pieces. Only nonempty spaces/tabs qualify, and line-sensitive parser
    /// positions remove candidates rather than forcing a break. Even wholly protected lines must
    /// update nesting so following lines see the right bracket depth.
    fn pieces(&self, line: &[&Token], nesting: &mut Nesting) -> Vec<Piece<'a>> {
        use radix_lexer::KeywordId;

        let source: &'a str = self.source;
        let keys: Vec<Option<KeywordId>> =
            line.iter().map(|token| self.keyword_id(token)).collect();
        let key_at = |i: usize| keys[i];
        // These productions consume a whole logical line, so protecting individual gaps is not
        // enough: any inserted newline could end the annotation or schema field prematurely.
        let annotation_line = line.first().is_some_and(|t| t.kind == TokenKind::At);
        let schema_line = keys.contains(&Some(KeywordId::Columna));
        // A physical source newline ends these lists even when bracket depth carries across it.
        // Added continuation rows do not run this reset: they still belong to this original line.
        nesting.list_depth = None;

        let mut pieces = Vec::with_capacity(line.len());
        // The first piece's gap is the line's indentation.
        let mut previous_end = line.first().map_or(0, |token| {
            let first = token.span.start as usize;
            source[..first].rfind('\n').map_or(0, |newline| newline + 1)
        });
        for (i, token) in line.iter().enumerate() {
            let start = token.span.start as usize;
            let end = token.span.end as usize;
            let gap = &source[previous_end.min(start)..start];
            let previous = i.checked_sub(1);

            let mut breakable = i >= HEAD_TOKENS
                && !gap.is_empty()
                && gap.chars().all(|c| c == ' ' || c == '\t')
                && !annotation_line
                && !schema_line;
            if breakable {
                let here = key_at(i);
                breakable = !matches!(here, Some(KeywordId::Si | KeywordId::Ex | KeywordId::Via))
                    && !matches!(
                        token.kind,
                        TokenKind::RegexString(_)
                            | TokenKind::LBrace
                            | TokenKind::RBrace
                            | TokenKind::RParen
                            | TokenKind::RBracket
                    );
            }
            if breakable && let Some(p) = previous {
                breakable = !matches!(key_at(p), Some(KeywordId::Redde | KeywordId::Via))
                    && !self.is_math_prefix_word(line[p]);
                if breakable && line[p].kind == TokenKind::Comma {
                    // Outside every bracket a comma belongs to a declaration
                    // head or a statement-level list, which a newline ends.
                    breakable = nesting.depth > 0 && nesting.list_depth != Some(nesting.depth);
                }
            }

            // Test the gap at the depth before this token. Updating first would misclassify a
            // comma next to a closing delimiter or lose the distinction from a nested call list.
            match token.kind {
                TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::LBrace
                | TokenKind::QuestionBracket
                | TokenKind::QuestionParen
                | TokenKind::BangBracket
                | TokenKind::BangParen => nesting.depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    nesting.depth = nesting.depth.saturating_sub(1);
                    if nesting
                        .list_depth
                        .is_some_and(|depth| nesting.depth < depth)
                    {
                        nesting.list_depth = None;
                    }
                }
                _ => {}
            }
            if matches!(
                key_at(i),
                Some(
                    KeywordId::Scribe
                        | KeywordId::Vide
                        | KeywordId::Mone
                        | KeywordId::Nota
                        | KeywordId::Ex
                )
            ) {
                nesting.list_depth = Some(nesting.depth);
            }

            pieces.push(Piece {
                gap,
                text: &source[start..end],
                breakable,
                after_comma: previous.is_some_and(|p| line[p].kind == TokenKind::Comma),
            });
            previous_end = end;
        }
        pieces
    }

    /// Greedily partition one original line into rows and append them, allowing protected overflow.
    /// All continuations use the original indent plus one fixed increment. Only the current row is
    /// reconsidered on overflow; this is not a globally optimal line-breaking algorithm.
    fn wrap_line(&mut self, line: &[&Token], nesting: &mut Nesting) {
        let pieces = self.pieces(line, nesting);
        // A multiline literal is indivisible, and measuring it as a single row would not model
        // its embedded line breaks. Preserve the entire token batch, after updating nesting above.
        if pieces.iter().any(|piece| piece.text.contains('\n')) {
            for piece in &pieces {
                self.out.push_str(piece.gap);
                self.out.push_str(piece.text);
            }
            return;
        }
        let indent = pieces.first().map_or("", |piece| piece.gap);
        let continuation = format!("{indent}{}", " ".repeat(CONTINUATION_INDENT));
        // A continuation replaces its first gap with the fixed indent; only gaps between
        // subsequent pieces contribute their original width. The first row keeps its own indent.
        let width_of = |row: &[usize], at: usize| -> usize {
            let lead = if at == 0 {
                indent
            } else {
                continuation.as_str()
            };
            let mut width = display_width(lead);
            for (k, &p) in row.iter().enumerate() {
                if k > 0 {
                    width += display_width(pieces[p].gap);
                }
                width += display_width(pieces[p].text);
            }
            width
        };

        let mut rows: Vec<Vec<usize>> = vec![Vec::new()];
        for i in 0..pieces.len() {
            let current = rows.len() - 1;
            rows[current].push(i);
            while width_of(&rows[rows.len() - 1], rows.len() - 1) > self.width {
                let at = rows.len() - 1;
                let last = &mut rows[at];
                let candidates: Vec<usize> = (1..last.len())
                    .filter(|&k| pieces[last[k]].breakable)
                    .collect();
                // Prefer a late comma boundary for readable argument groups, but only if the
                // prefix fills at least half the budget. Otherwise use the last eligible gap.
                let split = candidates
                    .iter()
                    .rev()
                    .find(|&&k| {
                        pieces[last[k]].after_comma && width_of(&last[..k], at) * 2 >= self.width
                    })
                    .or(candidates.last())
                    .copied();
                // With no legal gap, overflow is safer than splitting a token or changing a
                // line-sensitive construct. Later tokens may still offer a usable boundary.
                let Some(split) = split else {
                    break;
                };
                let tail = last.split_off(split);
                rows.push(tail);
            }
        }

        // Keep all unselected gap bytes. At a continuation's first piece the generated indent
        // substitutes for the selected gap, rather than being appended to its original spaces.
        for (at, row) in rows.iter().enumerate() {
            if at > 0 {
                self.out.push('\n');
                self.out.push_str(&continuation);
            }
            for (k, &p) in row.iter().enumerate() {
                if at == 0 || k > 0 {
                    self.out.push_str(pieces[p].gap);
                }
                self.out.push_str(pieces[p].text);
            }
        }
    }
}

/// Measure a text fragment with Unicode display-width rules, not byte/scalar length.
/// No terminal tab-stop expansion is performed; canonical emitter indentation uses spaces.
fn display_width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}
