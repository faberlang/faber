//! Character- and newline-aligned Rust lexical scrubbing for textual hygiene scans.
//!
//! [`scrub_rust_source`] blanks recognized Rust comments, quoted literals, and ASCII lifetime
//! spellings with ASCII spaces while preserving every newline (`\n`) and Unicode scalar count.
//! Recognition is intentionally approximate: it protects textual scanners from false positives
//! inside comments and literals without implementing a full Rust lexer or validating syntax.

use std::iter::Peekable;
use std::str::Chars;

use crate::{is_ident_continue, is_ident_start};

/// Blank recognized Rust comments and quoted regions while preserving source character positions.
///
/// Returns one Unicode scalar value per input scalar value, replacing removed characters with ASCII
/// spaces and preserving every newline (`\n`). Byte length and byte offsets need not be preserved
/// when non-ASCII text is blanked. Empty source yields an empty string; source is not mutated.
///
/// Recognition covers line comments, nested block comments, ordinary strings with escapes, raw and
/// byte-raw strings with matching hash counts, character literals, and ASCII lifetime spellings.
/// Quoted delimiters are blanked as well as bodies; ordinary byte-literal prefixes can remain. Rust
/// syntax is not validated, and the scanner is not a full Rust lexer. Unterminated comments or quoted
/// regions stay blank through end of input without an error; unrecognized forms may remain visible.
/// Use the result for textual hygiene scans, not parsing or byte-span diagnostics.
#[must_use]
pub fn scrub_rust_source(source: &str) -> String {
    Scrubber::new(source).finish()
}

/// Cursor-based scrubber that keeps delimiter handling local to each recognized lexical region.
struct Scrubber<'a> {
    chars: Peekable<Chars<'a>>,
    out: String,
    // Raw openers need a left boundary so ordinary names ending in `r` or `b` stay code.
    prev_ident: bool,
}

impl<'a> Scrubber<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            chars: source.chars().peekable(),
            out: String::with_capacity(source.len()),
            prev_ident: false,
        }
    }

    fn finish(mut self) -> String {
        while let Some(ch) = self.chars.next() {
            let was_ident = self.prev_ident;
            self.prev_ident = is_ident_continue(ch);
            self.scrub_code_char(ch, was_ident);
        }
        self.out
    }

    fn scrub_code_char(&mut self, ch: char, was_ident: bool) {
        match ch {
            'r' | 'b' if !was_ident => self.scrub_raw_string_or_code(ch),
            '/' if self.chars.peek() == Some(&'/') => self.scrub_line_comment(),
            '/' if self.chars.peek() == Some(&'*') => self.scrub_block_comment(),
            '"' => self.scrub_string(),
            '\'' => self.scrub_apostrophe(),
            _ => self.out.push(ch),
        }
    }

    fn scrub_raw_string_or_code(&mut self, prefix: char) {
        let Some((opener_rest, hashes)) = raw_string_open(prefix, &self.chars) else {
            self.out.push(prefix);
            return;
        };
        self.scrub_raw_string(opener_rest, hashes);
    }

    fn scrub_raw_string(&mut self, opener_rest: usize, hashes: usize) {
        self.out.push(' ');
        for _ in 0..opener_rest {
            self.chars.next();
            self.out.push(' ');
        }
        self.prev_ident = false;

        // Inner quotes and backslashes are payload until a quote has enough closing hashes.
        while let Some(ch) = self.chars.next() {
            if ch == '"' && closes_raw_string(&self.chars, hashes) {
                self.out.push(' ');
                for _ in 0..hashes {
                    self.chars.next();
                    self.out.push(' ');
                }
                return;
            }
            self.push_blank(ch);
        }
    }

    fn scrub_line_comment(&mut self) {
        self.chars.next();
        self.out.push_str("  ");
        while let Some(ch) = self.chars.next() {
            self.push_blank(ch);
            if ch == '\n' {
                return;
            }
        }
    }

    fn scrub_block_comment(&mut self) {
        // Rust block comments nest; stopping at the first close would expose comment prose
        // as code and potentially hide the actual code that follows it.
        self.chars.next();
        self.out.push_str("  ");
        let mut depth = 1usize;

        while let Some(ch) = self.chars.next() {
            if ch == '/' && self.chars.peek() == Some(&'*') {
                self.chars.next();
                self.out.push_str("  ");
                depth += 1;
                continue;
            }
            if ch == '*' && self.chars.peek() == Some(&'/') {
                self.chars.next();
                self.out.push_str("  ");
                depth -= 1;
                if depth == 0 {
                    return;
                }
                continue;
            }
            self.push_blank(ch);
        }
    }

    fn scrub_string(&mut self) {
        self.out.push(' ');
        self.scrub_quoted('"');
    }

    fn scrub_apostrophe(&mut self) {
        // Distinguish lifetimes ('ident) from char literals ('x' / '\x').
        // A closing quote within the short literal forms takes precedence
        // over the shared alphabetic prefix of a lifetime and char literal.
        self.out.push(' ');
        if looks_like_char_literal(&self.chars) {
            self.scrub_quoted('\'');
            return;
        }
        let Some(&next) = self.chars.peek() else {
            return;
        };
        if is_ident_start(next) {
            // Blank lifetime names too, keeping alignment without mistaking their
            // apostrophe for an unterminated character literal.
            self.scrub_lifetime_ident();
        } else {
            self.scrub_quoted('\'');
        }
    }

    fn scrub_lifetime_ident(&mut self) {
        while self.chars.peek().is_some_and(|&c| is_ident_continue(c)) {
            self.chars.next();
            self.out.push(' ');
        }
    }

    fn scrub_quoted(&mut self, delimiter: char) {
        while let Some(ch) = self.chars.next() {
            self.push_blank(ch);
            if ch == '\\' {
                if let Some(escaped) = self.chars.next() {
                    self.push_blank(escaped);
                }
            } else if ch == delimiter {
                return;
            }
        }
    }

    fn push_blank(&mut self, ch: char) {
        self.out.push(if ch == '\n' { '\n' } else { ' ' });
    }
}

/// Look past an already-consumed apostrophe for a one-character or one-escape quoted form.
///
/// This bounded lookahead protects alphabetic literals such as `'T'` from the lifetime heuristic.
/// Longer escape forms fall back to the main scanner; lookahead never consumes the real iterator.
fn looks_like_char_literal(chars: &Peekable<Chars<'_>>) -> bool {
    let mut lookahead = chars.clone();
    let Some(first) = lookahead.next() else {
        return false;
    };

    match first {
        '\\' => lookahead.next().is_some() && lookahead.next() == Some('\''),
        first if first != '\'' && first != '\n' => lookahead.next() == Some('\''),
        _ => false,
    }
}

/// Look ahead after a consumed `r` or `b` for a raw or byte-raw string opener.
///
/// Return `(remaining_opener_characters, hash_count)`, including the opening quote but excluding
/// `first`, without consuming the real iterator. `None` leaves the prefix to ordinary code handling.
/// The caller checks the preceding identifier boundary so a trailing `r` in a name is not an opener.
fn raw_string_open(first: char, chars: &Peekable<Chars<'_>>) -> Option<(usize, usize)> {
    let mut lookahead = chars.clone();
    let mut consumed = 0;
    if first == 'b' {
        if lookahead.next() != Some('r') {
            return None;
        }
        consumed += 1;
    }
    let mut hashes = 0;
    loop {
        match lookahead.next()? {
            '#' => {
                hashes += 1;
                consumed += 1;
            }
            '"' => return Some((consumed + 1, hashes)),
            _ => return None,
        }
    }
}

/// After a consumed quote, require the opener's number of hashes without consuming them yet.
/// Zero hashes accepts the quote itself; surplus hashes remain for ordinary code handling.
fn closes_raw_string(chars: &Peekable<Chars<'_>>, hashes: usize) -> bool {
    let mut lookahead = chars.clone();
    (0..hashes).all(|_| lookahead.next() == Some('#'))
}

#[cfg(test)]
#[path = "scrub_test.rs"]
mod tests;
