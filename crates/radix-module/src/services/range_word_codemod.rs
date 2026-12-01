//! Byte-preserving rewrite of zero-start `ab` range heads to the reader locale's range word.
//!
//! `itera ab 0 ‥ n sit i` and `itera ab 0 … n sit i` mean the same as
//! `itera ab ante n sit i` / `itera ante n sit i`. This service selects those heads from the parsed
//! syntax tree, then splices exactly the bytes from the `ab` keyword (or, for a later lockstep
//! source, from the written `0`) through the start of the upper bound. Every other byte—including
//! the upper bound, step, binders, coordinates, comments, and frontmatter—is copied untouched.
//!
//! Selection is structural. A clause qualifies only when its first source is a written
//! `0 ‥|… <end>` interval whose `0` is a plain integer token and whose end is a plain
//! non-negative integer literal, and no comment trivia sits inside the head. A later `cum`
//! source in the same clause qualifies under the same test.
//! If a clause's first source does not qualify, the whole clause is left alone so the lockstep
//! `with` group keeps its authored shape.
//!
//! The rewritten body is reparsed. The service refuses the document when a qualifying head
//! remains, when the sequence of iteration sources' range kind and bound texts changed, or when
//! any other lexical/parse failure appears. It returns owned text and never writes a file.

use crate::lexer::{self, Token, TokenKind};
use crate::locale::{KeywordSurface, LocalePack};
use crate::parser;
use crate::syntax::{
    DepthExceeded, Expr, ExprKind, ForMode, Literal, RangeKind, StmtKind, Visitor, walk_expr, walk_stmt,
};

/// Result of rewriting one source document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeWordCodemod {
    /// The rewritten document (the input unchanged when no zero-start head was found).
    pub source: String,
    /// Number of loop heads rewritten to an implied zero start.
    pub rewritten: usize,
}

/// Rewrite `ab 0 ‥ n` / `ab 0 … n` loop heads to `ab ante n` / `ab usque n`.
///
/// `source` is a whole document (optional frontmatter included); `pack` is its resolved reader
/// locale and supplies the replacement range word. The body is lexed and parsed before any edit is
/// selected, and only `ab`-mode iteration sources that are a written `0`-start interval qualify.
/// Name-level locale hints with preserved identifier syntax do not refuse the rewrite; genuine
/// lexical and structural errors do.
///
/// The splice boundaries are byte offsets from the parsed tokens and syntax spans, translated by
/// the frontmatter body offset; no source substring is searched for keywords and no HIR is
/// re-emitted. With the same pack, a successful output is a no-op on a subsequent call.
///
/// # Errors
///
/// Returns a message for malformed frontmatter, lexical or parse failures, a traversal that
/// exceeds the visitor depth budget, or a rewritten body that fails to parse, still contains a
/// qualifying head, or reports a different iteration-source sequence.
pub fn rewrite_zero_start_range_heads(pack: &LocalePack, source: &str) -> Result<RangeWordCodemod, String> {
    let split = crate::driver::split_frontmatter(source).map_err(|error| format!("invalid frontmatter: {error}"))?;
    let body_offset = split.body_byte_offset as usize;
    let body = split.body;
    let before = analyze(pack, body)?;
    if before.sites.is_empty() {
        return Ok(RangeWordCodemod { source: source.to_owned(), rewritten: 0 });
    }

    let surfaces = KeywordSurface::new(pack);
    let mut rewritten = String::with_capacity(source.len());
    let mut cursor = 0usize;
    // The replacement is normally shorter than the slice it replaces, so the body length is
    // tracked as a signed delta rather than inferred from the output's total length.
    let mut delta = 0isize;
    for site in &before.sites {
        let start = body_offset + site.splice_start as usize;
        let end = body_offset + site.end_start as usize;
        let word = surfaces.contextual_keyword(if site.inclusive {
            radix_lexer::KeywordId::Usque
        } else {
            radix_lexer::KeywordId::Ante
        });
        rewritten.push_str(&source[cursor..start]);
        rewritten.push_str(word);
        rewritten.push(' ');
        cursor = end;
        delta += word.len() as isize + 1 - (site.end_start - site.splice_start) as isize;
    }
    rewritten.push_str(&source[cursor..]);

    let body_end = (body_offset as isize + body.len() as isize + delta) as usize;
    let after = analyze(pack, &rewritten[body_offset..body_end])
        .map_err(|message| format!("rewrite did not re-parse: {message}"))?;
    if !after.sites.is_empty() {
        return Err(format!("rewrite left {} zero-start range head(s)", after.sites.len()));
    }
    if after.sources != before.sources {
        return Err("rewrite changed the iteration source sequence".to_owned());
    }
    Ok(RangeWordCodemod { source: rewritten, rewritten: before.sites.len() })
}

/// One qualifying head: the bytes to overwrite and the written range kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Site {
    /// First byte of the replaced slice: the `ab` keyword, or a later source's `0`.
    splice_start: u32,
    /// Start of the upper bound, where the untouched tail resumes.
    end_start: u32,
    /// Whether the written operator was `…` (inclusive) rather than `‥` (exclusive).
    inclusive: bool,
}

/// Structural facts of one document: qualifying heads and every iteration source's shape.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Analysis {
    /// Qualifying heads in ascending source order.
    sites: Vec<Site>,
    /// One entry per iteration source: its range kind and bound texts, or `None` when the source
    /// is not a written interval. Comparing the sequence before and after proves the rewrite only
    /// changed the start of the qualifying heads.
    sources: Vec<Option<(bool, String, Option<String>)>>,
}

/// Lex, parse, and walk one body, collecting qualifying heads and the source sequence.
fn analyze(pack: &LocalePack, body: &str) -> Result<Analysis, String> {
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
    // prevent an unrelated `range 0 .. n` migration. Genuine syntax errors still refuse.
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
        let first = parsed
            .errors
            .iter()
            .find(|error| {
                !error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "wrong_locale_keyword")
            })
            .map(|error| format!("{:?} {:?}", error.kind, error.args))
            .unwrap_or_default();
        return Err(format!(
            "source does not parse ({} error(s), first {first})",
            parsed.errors.len()
        ));
    }
    let program = parsed
        .program
        .ok_or_else(|| "parser returned no program".to_owned())?;

    let mut visitor = RangeVisitor {
        body,
        tokens: &tokens,
        identities: &identities,
        interner: &parsed.interner,
        sites: Vec::new(),
        sources: Vec::new(),
        depth_exceeded: false,
    };
    visitor.visit_program(&program);
    if visitor.depth_exceeded {
        return Err("source exceeds the syntax traversal depth budget".to_owned());
    }
    visitor.sites.sort_by_key(|site| site.splice_start);
    Ok(Analysis { sites: visitor.sites, sources: visitor.sources })
}

/// Walks every statement, reading `ab`-mode iteration clauses against the token stream.
struct RangeVisitor<'a> {
    /// Body text the token spans and syntax spans index into.
    body: &'a str,
    /// Body tokens in source order, trivia included.
    tokens: &'a [Token],
    /// Reader-locale keyword identities, keyed by the interned spelling.
    identities: &'a std::collections::HashMap<String, String>,
    /// Interner that owns the identifiers in `identities`.
    interner: &'a crate::lexer::Interner,
    /// Qualifying heads found so far.
    sites: Vec<Site>,
    /// Every iteration source's range kind and bound texts, in visit order.
    sources: Vec<Option<(bool, String, Option<String>)>>,
    /// Set when a guarded walker refused to descend; the analysis is then incomplete.
    depth_exceeded: bool,
}

impl<'a> RangeVisitor<'a> {
    /// Resolve one token's reader keyword identity, if it is an identifier.
    fn keyword(&self, token: &Token) -> Option<&str> {
        match &token.kind {
            TokenKind::Ident(symbol) => self
                .identities
                .get(self.interner.resolve(*symbol))
                .map(String::as_str),
            _ => None,
        }
    }

    /// Index of the last non-trivia token ending at or before `at`.
    fn previous_nontrivia(&self, at: u32) -> Option<usize> {
        self.tokens
            .iter()
            .enumerate()
            .rev()
            .find(|(_, token)| !token.kind.is_trivia() && token.span.end <= at)
            .map(|(index, _)| index)
    }

    /// Text of a source span in the body.
    fn text(&self, start: u32, end: u32) -> String {
        self.body[start as usize..end as usize].to_owned()
    }

    /// Record one iteration source's structural facts and, when it qualifies, its splice.
    fn record_source(&mut self, clause_index: usize, first_keyword: &str, source: &Expr) -> Option<Site> {
        let ExprKind::Range(range) = &source.kind else {
            self.sources.push(None);
            return None;
        };
        let inclusive = matches!(range.kind, RangeKind::Inclusive);
        let step = range
            .step
            .as_ref()
            .map(|step| self.text(step.span.start, step.span.end));
        self.sources
            .push(Some((inclusive, self.text(range.end.span.start, range.end.span.end), step)));
        if range.implied_start {
            return None;
        }
        // Only a written plain `0` start is rewritable: `Literal::Int(0)` alone also
        // admits `0x0`/`0_0`, whose authored spelling must stay visible.
        if !matches!(&range.start.kind, ExprKind::Literal(Literal::Int(0))) {
            return None;
        }
        let start_token = self
            .tokens
            .iter()
            .position(|token| !token.kind.is_trivia() && token.span.start == range.start.span.start)?;
        if self.text(self.tokens[start_token].span.start, self.tokens[start_token].span.end) != "0" {
            return None;
        }
        // Implied range words are ascending-only, so only migrate an end whose direction is
        // known from a plain, non-negative decimal integer literal.
        if !matches!(&range.end.kind, ExprKind::Literal(Literal::Int(_)))
            || !self
                .text(range.end.span.start, range.end.span.end)
                .bytes()
                .all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let separator = self.tokens[start_token + 1..]
            .iter()
            .find(|token| !token.kind.is_trivia())?;
        if !matches!(separator.kind, TokenKind::DotDot | TokenKind::Ellipsis) {
            return None;
        }
        let keyword = self.previous_nontrivia(source.span.start)?;
        let expected = if clause_index == 0 { first_keyword } else { "cum" };
        if self.keyword(&self.tokens[keyword]) != Some(expected) {
            return None;
        }
        // A comment anywhere between the keyword and the upper bound keeps the authored
        // head: its bytes are not part of the replaced slice in a predictable place.
        if self.tokens[keyword + 1..]
            .iter()
            .take_while(|token| token.span.start < range.end.span.start)
            .any(|token| token.kind.is_comment())
        {
            return None;
        }
        let splice_start = if clause_index == 0 {
            self.tokens[keyword].span.start
        } else {
            range.start.span.start
        };
        Some(Site { splice_start, end_start: range.end.span.start, inclusive })
    }
    fn record_clauses(&mut self, clauses: &[crate::syntax::ForClause]) {
        for clause in clauses {
            if !matches!(clause.mode, ForMode::Range) {
                continue;
            }
            let mut head_qualified = false;
            for (index, source) in clause.sources.iter().enumerate() {
                let site = self.record_source(index, "ab", source);
                if index == 0 {
                    head_qualified = site.is_some();
                }
                if head_qualified && let Some(site) = site {
                    self.sites.push(site);
                }
            }
        }
    }
}

impl Visitor for RangeVisitor<'_> {
    fn on_depth_exceeded(&mut self, _exceeded: DepthExceeded) {
        self.depth_exceeded = true;
    }

    fn visit_stmt(&mut self, stmt: &crate::syntax::Stmt) {
        if let StmtKind::For(itera) = &stmt.kind {
            self.record_clauses(&itera.clauses);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::CarriedReduce(reduction) => self.record_clauses(&reduction.clauses),
            ExprKind::Reduce(reduction) => {
                let site = self.record_source(0, radix_lexer::KeywordId::Ex.canonical_key(), &reduction.source);
                if reduction.lockstep.is_empty()
                    && let Some(site) = site
                {
                    self.sites.push(site);
                }
                for source in &reduction.lockstep {
                    self.record_source(1, radix_lexer::KeywordId::Ex.canonical_key(), source);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "range_word_codemod_test.rs"]
mod tests;
