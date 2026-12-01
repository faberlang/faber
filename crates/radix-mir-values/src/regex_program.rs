//! Compiled regular expressions and dialect admission for the MIR interpreter.
//!
//! [`RegexProgram::compile`] accepts pattern text, checks the `regex_syntax` AST for dialect
//! exclusions, then builds the native `regex` engine. Admission and engine construction must both
//! succeed before a carrier escapes; searches, splitting, and replacement reuse that engine.
//! Failures are strings of the form `<construct id>: <detail>`: the id is stable, while the
//! detail is explanatory text rather than a diagnostic identity. This module allocates data but
//! does not emit diagnostics, read files, or invoke a host.
//!
//! Source-literal decoding and flag-prefix construction belong to `lib.rs`; text conversion and
//! its recovery channel belong to `conversio/scalar.rs`. Callers supply regex syntax, not quoted
//! Faber source, and own any caching (`lib.rs` caches literals per execution). No interner, type
//! arena, or source span accompanies the pattern here. `runtime.rs` dispatches operations on
//! `Value::Regex`, and `value.rs` owns [`MatchValue`]. Engine byte positions become half-open
//! Unicode scalar-value offsets at this boundary. Match records own their text and captures, so
//! a caller can retain them after dropping the searched string without carrying an offset table.

use crate::value::MatchValue;
use regex_syntax::ast::{self, Ast, ClassSetItem, Flag, FlagsItemKind, LiteralKind, Visitor};

/// Largest admitted bound in a counted repetition; larger bounds are rejected as `syntax`.
const MAX_REPEAT_COUNT: u32 = 1000;

/// An admitted pattern and its reusable native search engine.
///
/// Construction checks both the dialect restrictions and engine compilation. The pattern is
/// retained exactly as supplied, including inline flags; equality compares that text, not the
/// languages recognized by two expressions. Query results own their strings and do not borrow
/// the pattern or searched text.
#[derive(Debug)]
pub struct RegexProgram {
    /// Exact constructor input, also used as the equality identity.
    pattern: String,
    /// Engine built only after the AST passes dialect admission.
    compiled: regex::Regex,
}

impl PartialEq for RegexProgram {
    // Equality is the runtime pattern identity, not a costly language-equivalence check.
    // Even redundant flags or equivalent alternative spellings remain distinct identities.
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern
    }
}

impl RegexProgram {
    /// Admit and compile pattern text without altering its spelling.
    ///
    /// The empty pattern is accepted. Inline flags are part of `pattern`; there is no separate
    /// flag argument or source-literal escape processing here. The visitor permits flag changes
    /// for `i`, `m`, `s`, and `x`; Unicode matching remains enabled by the engine's default rather
    /// than by an admitted `u` switch. Calling this again recompiles even an identical pattern.
    ///
    /// # Errors
    ///
    /// Returns `<construct id>: <detail>` for parser errors, dialect exclusions, or engine build
    /// failures (including the engine's size limit). Build failures use the `syntax` id. Only the
    /// first failing phase is reported, not an inventory of every excluded construct. No
    /// partially compiled carrier escapes on error, and callers must not match detail prose.
    pub fn compile(pattern: &str) -> Result<Self, String> {
        validate(pattern).map_err(|reject| reject.payload())?;
        let compiled = regex::RegexBuilder::new(pattern)
            .build()
            .map_err(|err| Reject::syntax(compile_detail(&err.to_string())).payload())?;
        Ok(Self {
            pattern: pattern.to_owned(),
            compiled,
        })
    }

    /// Borrow the exact pattern supplied to [`Self::compile`], including inline flags.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Test for any match in `text`, without allocating a match record or recompiling.
    ///
    /// This is a search, not an implicit whole-text match; anchors in the pattern control that.
    #[must_use]
    pub fn is_match(&self, text: &str) -> bool {
        self.compiled.is_match(text)
    }

    /// Return the leftmost-first match, or `None` when `text` contains no match.
    ///
    /// The owned [`MatchValue`] has a half-open span measured in Unicode scalar values, not bytes
    /// or grapheme clusters. Group zero is the whole match, and a nonparticipating capture is
    /// `None` rather than an empty string. All capture slots retain their pattern indices, even
    /// when a group does not participate. A participating empty capture is `Some("")`, and an
    /// empty whole match is still `Some`. The name table follows capture-index order.
    pub fn find(&self, text: &str) -> Option<MatchValue> {
        let captures = self.compiled.captures(text)?;
        // Engine offsets are UTF-8 boundaries, but the runner exposes scalar counts. Count the
        // prefix once here; match_value only needs to count the whole match to obtain its end.
        let start = text[..captures.get(0)?.start()].chars().count();
        Some(self.match_value(&captures, start))
    }

    /// Return all non-overlapping matches from left to right, or an empty vector if none exist.
    ///
    /// Records use the same owned captures and scalar-value offsets as [`Self::find`]. The
    /// engine suppresses an empty match at the previous match's end: `a*` over `baaac` yields
    /// spans `(0, 0)`, `(1, 4)`, `(5, 5)`. An empty pattern over `ab` matches at all three
    /// scalar boundaries. Iteration remains over the original text so anchors retain context.
    #[must_use]
    pub fn find_all(&self, text: &str) -> Vec<MatchValue> {
        let mut found = Vec::new();
        let mut counted_bytes = 0;
        let mut counted_points = 0;
        for captures in self.compiled.captures_iter(text) {
            let Some(whole) = captures.get(0) else {
                continue;
            };
            // Ordered, non-overlapping captures let us count only the gap since the last end.
            // Recounting every prefix would repeatedly scan the same Unicode text.
            let start = counted_points + text[counted_bytes..whole.start()].chars().count();
            let value = self.match_value(&captures, start);
            counted_points = value.end;
            counted_bytes = whole.end();
            found.push(value);
        }
        found
    }

    /// Return the owned pieces between matches, using [`Self::find_all`]'s empty-match rule.
    ///
    /// Leading, trailing, and adjacent-separator empty pieces are kept; capture groups are never
    /// spliced into the result. No match yields one piece containing all of `text`, including
    /// one empty piece for empty text. Slicing uses engine byte boundaries, so no offset map is
    /// needed.
    #[must_use]
    pub fn split(&self, text: &str) -> Vec<String> {
        self.compiled.split(text).map(str::to_owned).collect()
    }

    /// Replace every non-overlapping match with literal `replacement` text.
    ///
    /// `$1`, `${name}`, and `\1` are not capture references. Replacement text is not searched
    /// again, and iteration uses [`Self::find_all`]'s empty-match rule. No match returns an owned
    /// copy of `text`; an empty replacement removes matched text.
    #[must_use]
    pub fn replace_all_literal(&self, text: &str, replacement: &str) -> String {
        self.compiled
            .replace_all(text, regex::NoExpand(replacement))
            .into_owned()
    }

    /// Replace match `i` with `replacements[i]`, without expansion or rescanning.
    ///
    /// The caller supplies exactly one string per match of this pattern over this `text`, in
    /// [`Self::find_all`] order. The runner uses this after a lowered loop has evaluated a
    /// replacement closure for each match; this function does not invoke the closure itself.
    /// Returns `None` if there are fewer or more replacements than matches, discarding the
    /// partial result rather than padding or ignoring replacements. No matches and no
    /// replacements yield a copy of `text`. Neither input is mutated; failure cannot undo any
    /// effects the caller already performed while computing the replacement strings.
    pub fn replace_each(&self, text: &str, replacements: &[String]) -> Option<String> {
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        let mut taken = replacements.iter();
        for found in self.compiled.find_iter(text) {
            out.push_str(&text[last..found.start()]);
            out.push_str(taken.next()?);
            last = found.end();
        }
        if taken.next().is_some() {
            return None;
        }
        out.push_str(&text[last..]);
        Some(out)
    }

    /// Copy one capture set from this engine into the runner's match representation.
    ///
    /// `start` is the whole match's scalar offset in the searched text. Captures must come from
    /// this compiled pattern so the name-to-index table agrees with the numbered groups.
    /// Group zero and all optional groups keep the engine's numbering; names include groups
    /// that did not participate in this particular match.
    fn match_value(&self, captures: &regex::Captures<'_>, start: usize) -> MatchValue {
        let whole = captures.get(0).map_or("", |found| found.as_str());
        let groups = captures
            .iter()
            .map(|group| group.map(|found| found.as_str().to_owned()))
            .collect();
        let names = self
            .compiled
            .capture_names()
            .enumerate()
            .filter_map(|(index, name)| name.map(|name| (name.to_owned(), index)))
            .collect();
        MatchValue {
            text: whole.to_owned(),
            start,
            end: start + whole.chars().count(),
            groups,
            names,
        }
    }
}

/// Escape pattern metacharacters so `text` can be embedded as literal pattern text.
///
/// Uses the engine's escaper for `\ . + * ? ( ) | [ ] { } ^ $ # & - ~` and leaves other
/// characters, including non-ASCII text, unchanged. The result is not anchored and is not a
/// Faber string literal: callers still own any source-language quoting. Empty input yields
/// an empty pattern string. Whitespace is not escaped; if embedding in an active `x` flag scope,
/// disable that flag locally when spaces or line breaks must be matched literally.
pub fn escape(text: &str) -> String {
    regex_syntax::escape(text)
}

/// Internal rejection facts, kept separate until the public string boundary.
struct Reject {
    /// Stable construct category, independent of the engine's explanatory wording.
    id: &'static str,
    /// Parser, admission-check, or compiler explanation; not a machine-readable identity.
    detail: String,
}

impl Reject {
    /// Pair a known construct category with an owned explanation.
    fn new(id: &'static str, detail: impl Into<String>) -> Self {
        Self {
            id,
            detail: detail.into(),
        }
    }

    /// Use the fallback category for malformed patterns and uncategorized engine failures.
    fn syntax(detail: impl Into<String>) -> Self {
        Self::new("syntax", detail)
    }

    /// Preserve the leading category and separator expected by conversion-error consumers.
    fn payload(&self) -> String {
        format!("{}: {}", self.id, self.detail)
    }
}

/// The last `error: …` line of the engine's multi-line message, or the whole
/// message when it has none.
fn compile_detail(message: &str) -> String {
    message
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("error: "))
        .unwrap_or(message)
        .to_owned()
}

/// Parse with the engine's grammar, then reject AST forms outside the admitted dialect.
///
/// Parsing and visiting stop at their first failure; this is not a multi-diagnostic pass.
/// Success admits the syntax only: the engine build can still reject semantic details or size.
/// Keeping the original AST, rather than inspecting the engine's normalized representation,
/// preserves distinctions such as the spelling of an escape or a directly stacked quantifier.
fn validate(pattern: &str) -> Result<(), Reject> {
    let parsed = ast::parse::Parser::new()
        .parse(pattern)
        .map_err(|err| classify_parse_error(pattern, &err))?;
    ast::visit(&parsed, DialectVisitor)
}

/// Map a `regex_syntax` AST parse error to a construct id. Lookaround and
/// backreferences have their own error kinds; atomic groups, conditionals,
/// recursion and named backreferences surface as `FlagUnrecognized` or
/// `EscapeUnrecognized`, so the id comes from the character at the error span.
fn classify_parse_error(pattern: &str, err: &ast::Error) -> Reject {
    let detail = err.kind().to_string();
    let offset = err.span().start.offset;
    let rest = pattern.get(offset..).unwrap_or("");
    let at = rest.chars().next();
    let id = match err.kind() {
        ast::ErrorKind::UnsupportedBackreference => "backreference",
        ast::ErrorKind::UnsupportedLookAround => {
            if rest.starts_with("(?<") {
                "lookbehind"
            } else {
                "lookahead"
            }
        }
        ast::ErrorKind::EscapeUnrecognized if rest.starts_with("\\k") => "backreference",
        ast::ErrorKind::FlagUnrecognized if rest.starts_with("P=") => "backreference",
        ast::ErrorKind::FlagUnrecognized if rest.starts_with("P>") => "recursion",
        ast::ErrorKind::FlagUnrecognized => match at {
            Some('>') => "atomic_group",
            Some('(') => "conditional",
            Some(c) if c.is_ascii_digit() || c == '&' || c == '+' => "recursion",
            Some(c) if c.is_ascii_alphabetic() => "unsupported_flag",
            _ => "syntax",
        },
        _ => "syntax",
    };
    Reject::new(id, detail)
}

/// Reject engine-accepted extensions without maintaining a second regex parser.
///
/// The visitor is stateless: scoped flag interpretation and ordinary syntax checks remain the
/// engine's responsibility. Both AST nodes and character-class items need admission hooks.
struct DialectVisitor;

impl DialectVisitor {
    /// Allow only `i`, `m`, `s`, and `x`, whether a flag is enabled or negated.
    fn check_flags(flags: &ast::Flags) -> Result<(), Reject> {
        for item in &flags.items {
            if let FlagsItemKind::Flag(flag) = &item.kind {
                match flag {
                    Flag::CaseInsensitive
                    | Flag::MultiLine
                    | Flag::DotMatchesNewLine
                    | Flag::IgnoreWhitespace => {}
                    // `R` is a CRLF flag letter to the Rust parser and the
                    // recursion spelling `(?R)` to the dialect.
                    Flag::CRLF => {
                        return Err(Reject::new("recursion", "recursion is not supported"));
                    }
                    Flag::SwapGreed | Flag::Unicode => {
                        return Err(Reject::new(
                            "unsupported_flag",
                            format!("flag {flag:?} is not supported"),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Refuse the engine's `\u` and `\U` literal spellings, leaving other escapes to the parser.
    fn check_literal(kind: &LiteralKind) -> Result<(), Reject> {
        match kind {
            LiteralKind::HexFixed(
                ast::HexLiteralKind::UnicodeShort | ast::HexLiteralKind::UnicodeLong,
            )
            | LiteralKind::HexBrace(
                ast::HexLiteralKind::UnicodeShort | ast::HexLiteralKind::UnicodeLong,
            ) => Err(Reject::syntax("\\u and \\U escapes are not supported")),
            _ => Ok(()),
        }
    }

    /// Reject stacked quantifiers and counted bounds above the admission cap.
    ///
    /// The parser represents a possessive-looking suffix as a greedy `+` around a repetition;
    /// distinguish that category from other directly nested repetitions. This check does not
    /// reject repetition nested through an explicit group, such as `(a+)+`.
    fn check_repetition(rep: &ast::Repetition) -> Result<(), Reject> {
        if matches!(&*rep.ast, Ast::Repetition(_)) {
            let possessive = matches!(rep.op.kind, ast::RepetitionKind::OneOrMore) && rep.greedy;
            return Err(if possessive {
                Reject::new("possessive", "possessive quantifiers are not supported")
            } else {
                Reject::syntax("repetition of a repetition")
            });
        }
        let over = match &rep.op.kind {
            ast::RepetitionKind::Range(
                ast::RepetitionRange::Exactly(n) | ast::RepetitionRange::AtLeast(n),
            ) => *n > MAX_REPEAT_COUNT,
            ast::RepetitionKind::Range(ast::RepetitionRange::Bounded(m, n)) => {
                *m > MAX_REPEAT_COUNT || *n > MAX_REPEAT_COUNT
            }
            _ => false,
        };
        if over {
            return Err(Reject::syntax("repetition count exceeds 1000"));
        }
        Ok(())
    }
}

impl Visitor for DialectVisitor {
    type Output = ();
    type Err = Reject;

    // The walk has no accumulated state; reaching the end is the admission result.
    fn finish(self) -> Result<(), Reject> {
        Ok(())
    }

    // Check outer nodes before their children so a refused extension stops the walk early.
    fn visit_pre(&mut self, node: &Ast) -> Result<(), Reject> {
        match node {
            Ast::Flags(set) => Self::check_flags(&set.flags),
            Ast::Group(group) => match &group.kind {
                ast::GroupKind::NonCapturing(flags) => Self::check_flags(flags),
                _ => Ok(()),
            },
            Ast::Repetition(rep) => Self::check_repetition(rep),
            Ast::Literal(lit) => Self::check_literal(&lit.kind),
            Ast::Assertion(assertion) => match assertion.kind {
                ast::AssertionKind::StartLine
                | ast::AssertionKind::EndLine
                | ast::AssertionKind::StartText
                | ast::AssertionKind::EndText
                | ast::AssertionKind::WordBoundary
                | ast::AssertionKind::NotWordBoundary => Ok(()),
                _ => Err(Reject::syntax("word boundary variant is not supported")),
            },
            _ => Ok(()),
        }
    }

    // Literal escapes can occur inside classes too; bracket nesting is an engine extension.
    // Range endpoints live inside a Range item and are not visited separately by the AST walker,
    // so the escape-kind restriction currently covers standalone class literals only.
    fn visit_class_set_item_pre(&mut self, item: &ClassSetItem) -> Result<(), Reject> {
        match item {
            ClassSetItem::Bracketed(_) => Err(Reject::syntax("nested character class")),
            ClassSetItem::Literal(lit) => Self::check_literal(&lit.kind),
            _ => Ok(()),
        }
    }

    // Set algebra is accepted by the engine but is not admitted by this boundary.
    fn visit_class_set_binary_op_pre(&mut self, _op: &ast::ClassSetBinaryOp) -> Result<(), Reject> {
        Err(Reject::syntax("character class set operation"))
    }
}

#[cfg(test)]
#[path = "regex_program_test.rs"]
mod regex_program_test;

/// Whether a Unicode scalar has the Unicode Alphabetic derived property.
pub fn char_is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// Whether a Unicode scalar has the Unicode White_Space property.
pub fn char_is_space(c: char) -> bool {
    c.is_whitespace()
}

/// Whether a Unicode scalar has the Unicode Uppercase derived property.
pub fn char_is_upper(c: char) -> bool {
    c.is_uppercase()
}

/// Whether a Unicode scalar has the Unicode Lowercase derived property.
pub fn char_is_lower(c: char) -> bool {
    c.is_lowercase()
}

/// Whether a Unicode scalar is in the ASCII range U+0000 through U+007F.
pub fn char_is_ascii(c: char) -> bool {
    c.is_ascii()
}

/// Whether a Unicode scalar has general category Control (Cc).
pub fn char_is_control(c: char) -> bool {
    c.is_control()
}

/// Whether a Unicode scalar has general category Decimal_Number (Nd).
///
/// The Unicode data is supplied by the same `regex-syntax` version used by the
/// runtime's regex implementation. This does not include other numeric characters.
///
/// # Errors
/// Returns an error if the built-in Unicode category cannot be loaded.
pub fn char_is_decimal_digit(c: char) -> Result<bool, &'static str> {
    use regex_syntax::hir::{Class, HirKind};
    use std::sync::OnceLock;

    static DIGITS: OnceLock<Result<regex_syntax::hir::ClassUnicode, &'static str>> =
        OnceLock::new();
    let digits = DIGITS
        .get_or_init(|| {
            let hir = regex_syntax::Parser::new()
                .parse(r"\p{Nd}")
                .map_err(|_| "Unicode decimal category unavailable")?;
            match hir.kind() {
                HirKind::Class(Class::Unicode(class)) => Ok(class.clone()),
                _ => Err("Unicode decimal category is not a Unicode class"),
            }
        })
        .as_ref()
        .map_err(|error| *error)?;
    Ok(digits
        .ranges()
        .binary_search_by(|range| {
            if range.end() < c {
                std::cmp::Ordering::Less
            } else if range.start() > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok())
}
