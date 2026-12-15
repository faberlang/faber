//! Arm-head pattern parsing for `discerne`, separate from expression and declaration binders.
//!
//! `stmt` calls `parse_patterns` after consuming `casu`. This module consumes the shared
//! `Parser` token stream and reader identity tables, returning nonempty `Pattern` vectors in
//! subject order. `aut` groups alternatives within one subject; `{` or `ergo` remains unconsumed
//! for the arm-body parser. Symbols belong to the parser's interner and spans keep lexer byte
//! coordinates; there is no pattern-specific side table.
//!
//! Atoms are wildcards, selected literals, unresolved names/paths, or type expressions with
//! optional alias/payload bindings. Payload binding lists are shallow; type expressions reuse
//! `types`, including its generic and figure grammar. Resolution, binding compatibility,
//! closed-set membership, and exhaustiveness belong to `radix_semantic`, whose `lower::pattern`
//! consumes these syntax forms. A parsed type candidate is not proof that the name is a type.
//!
//! Malformed heads return structured `ParseError` values without local synchronization. Selected
//! migration cases instead append diagnostics to the shared error buffer and retain syntax;
//! `Ok` therefore does not mean the head is error-free. Enclosing statement/block parsing owns
//! recovery. Effects are limited to parser state and interning; no files or processes are used.

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::TokenKind;
use radix_syntax::{ExtractField, Ident, Literal, PathPattern, Pattern, PatternBind};

// PATTERN PARSING

impl Parser {
    /// Parse a nonempty arm-head pattern vector after the caller has consumed `casu`.
    ///
    /// The shape is `pattern (cum pattern)*`, where each `pattern` can be an `aut`-separated
    /// alternative group. Entries preserve subject order, but this parser does not compare
    /// their count with the `discerne` subject count. Reader maps determine keyword spellings.
    /// Success leaves `{` or `ergo` for the caller's body parser.
    ///
    /// A retired comma separator appends `discerne_pattern_comma_retired` once per invocation
    /// and continues as if it were `cum`. A comma immediately before a body marker is consumed
    /// with that same diagnostic; a `cum` there still requires another pattern.
    ///
    /// # Errors
    ///
    /// Returns an atom/binding/type error, or `item_list_missing_separator` when neither a
    /// separator nor a body marker follows a pattern. The cursor may already have advanced;
    /// no local rewind or synchronization occurs. `Ok` can still have appended diagnostics.
    pub(super) fn parse_patterns(&mut self) -> Result<Vec<Pattern>, ParseError> {
        let mut patterns = Vec::new();
        let mut comma_reported = false;

        loop {
            patterns.push(self.parse_pattern()?);
            if self.eat(&TokenKind::Comma) {
                if !comma_reported {
                    comma_reported = true;
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::MatchPatternCommaRetired,
                        ParseErrorKind::PatternInvalid,
                        self.previous_span(),
                    ));
                }
                if self.check(&TokenKind::LBrace)
                    || self.check(&TokenKind::Therefore)
                    || self.check_keyword_ident(TokenKind::Ergo)
                {
                    break;
                }
                continue;
            }
            if self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                continue;
            }
            if self.check(&TokenKind::LBrace)
                || self.check(&TokenKind::Therefore)
                || self.check_keyword_ident(TokenKind::Ergo)
            {
                break;
            }
            return Err(ParseError::from_id(
                DiagnosticId::ItemListMissingSeparator,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("family", "item_list")
            .with_arg("position", "pattern_list")
            .with_arg("expected", "cum between patterns"));
        }

        Ok(patterns)
    }

    /// Parse one subject's atom or flat `aut` alternative group.
    ///
    /// One atom is returned unchanged; `Pattern::Or` is constructed only for two or more atoms
    /// in authored order. `aut` binds more tightly than the outer `cum` subject separator.
    /// Binding agreement and alternative compatibility are semantic obligations. Each consumed
    /// `aut` must be followed by an atom; atom errors propagate without rolling the cursor back.
    fn parse_pattern(&mut self) -> Result<Pattern, ParseError> {
        let first = self.parse_pattern_atom()?;
        if !self.eat_keyword_ident(TokenKind::Aut) {
            return Ok(first);
        }

        let mut alternatives = vec![first];
        loop {
            alternatives.push(self.parse_pattern_atom()?);
            if !self.eat_keyword_ident(TokenKind::Aut) {
                break;
            }
        }
        Ok(Pattern::Or(alternatives))
    }

    /// Parse a wildcard, selected literal, type candidate, or unresolved name/path.
    ///
    /// Wildcards and literals return immediately and do not take binding suffixes. A known type
    /// candidate not followed by `.` goes through `parse_type`, retaining the full type grammar,
    /// then an optional suffix. Other identifier heads become `Pattern::Ident` for one segment
    /// or `Pattern::Path` for two or more dotted segments, also with an optional suffix. Path
    /// order and the span through the last consumed name/binding are preserved.
    ///
    /// Name/type classification is syntactic and file-wide, not scope-aware resolution. Paths
    /// are not required to resolve as variants here. A missing suffix is stored as `None`.
    ///
    /// # Errors
    ///
    /// Propagates type, name, and suffix errors. An unrecognized head reports `PatternInvalid`
    /// at the current grammar token; arbitrary operators, calls, and nested payload patterns
    /// are not parsed as expressions to recover a match head.
    fn parse_pattern_atom(&mut self) -> Result<Pattern, ParseError> {
        if let TokenKind::Underscore(_) = self.peek().kind {
            let span = self.peek().span;
            self.advance();
            return Ok(Pattern::Wildcard(span));
        }

        if let Some(literal) = self.try_parse_pattern_literal() {
            return Ok(literal);
        }

        if let TokenKind::Ident(sym) = self.peek().kind
            && !matches!(
                self.peek_at(1).kind,
                TokenKind::Dot | TokenKind::LParen | TokenKind::LtAscii
            )
            && radix_lexer::is_retired_nan_value_spelling(self.interner.resolve(sym))
        {
            let spelling = self.interner.resolve(sym).to_owned();
            return Err(self.retired_nan_value_error(spelling));
        }

        // Literals and wildcards must win before name classification. The null type is not a
        // null-value literal here: it selects the scrutinee's null union member. A following dot
        // instead keeps even a known type spelling in the unresolved path branch. Reusing the
        // full type parser preserves bounded-family and tensor-figure arguments for analysis.
        if (self.check_keyword_ident(TokenKind::Nulla)
            || self.check_null_type_word()
            || self.peek_starts_type_name())
            && !matches!(self.peek_at(1).kind, TokenKind::Dot)
        {
            let ty = self.parse_type()?;
            let bind = self.parse_pattern_bind()?;
            return Ok(Pattern::Type(ty, bind));
        }

        if let TokenKind::Ident(_) = self.peek().kind {
            let start = self.current_span();
            let mut segments = Vec::new();
            // The path head canonicalizes through the reader pack, so a
            // localized surface (`case ConversionFault.Failed`) matches the
            // same prelude-registered union identity as its annotation and
            // construction; unmapped heads stay authored (ordinary unions).
            let head = self.parse_ident()?;
            segments.push(self.canonical_type_ident(head));

            while self.eat(&TokenKind::Dot) {
                segments.push(self.parse_ident()?);
            }

            let bind = self.parse_pattern_bind()?;

            if segments.len() == 1 {
                return Ok(Pattern::Ident(segments.remove(0), bind));
            }

            let span = start.merge(self.previous_span());
            return Ok(Pattern::Path(PathPattern {
                segments,
                bind,
                span,
            }));
        }

        Err(ParseError::from_id(
            DiagnosticId::PatternInvalid,
            ParseErrorKind::PatternInvalid,
            self.current_span(),
        )
        .with_arg("wildcard", "_")
        .with_arg("identifier", "identifier"))
    }

    /// Parse an optional whole-value alias or shallow payload-binding suffix.
    ///
    /// `ut name` returns `Some(PatternBind::Alias(...))`. A `sit` or `varia` head returns
    /// `Some(PatternBind::Bindings { ... })` with a nonempty, source-ordered list of names and
    /// optional per-name aliases. `None` means no suffix was present and consumes nothing.
    /// The mutability is recorded, not semantically approved; lowering currently diagnoses
    /// mutable payload bindings.
    ///
    /// # Errors
    ///
    /// Propagates required-name or binding-list failures after consuming the suffix head.
    /// The shared binder parser also consumes refused `fixum`/`de` heads, appends a diagnostic,
    /// and recovers as an immutable binding; those cases can return `Ok(Some(...))`.
    fn parse_pattern_bind(&mut self) -> Result<Option<PatternBind>, ParseError> {
        let bind = if self.eat_keyword_ident(TokenKind::Ut) {
            let alias = self.parse_ident()?;
            Some(PatternBind::Alias(alias))
        } else if self.binder_head_word_at(0) {
            let mutability = self.parse_binder_mutability()?;
            let bindings = self.parse_pattern_bind_list()?;
            Some(PatternBind::Bindings {
                mutability,
                bindings,
            })
        } else {
            None
        };

        Ok(bind)
    }

    /// Parse a nonempty comma-separated list of `name` or `name ut alias` payload selections.
    ///
    /// Returns `ExField` entries in authored order, with `alias: None` when no rename was
    /// written. It leaves `{`, `ergo`, `cum`, and `aut` unconsumed for their enclosing grammar.
    /// A comma followed by a name and binder head also remains unconsumed so `parse_patterns`
    /// can report it as the retired subject-pattern separator. Other commas belong to this
    /// binding list, even when the following name could look like a variant.
    ///
    /// # Errors
    ///
    /// Required names and aliases must parse as identifiers. A consumed comma before `{`,
    /// `ergo`, or `cum` reports `item_list_trailing_comma`; a non-boundary without a comma reports
    /// `item_list_missing_separator`. Commas before other invalid heads reach name parsing.
    /// No nested binding shape or constructor-payload arity is checked here.
    fn parse_pattern_bind_list(&mut self) -> Result<Vec<ExtractField>, ParseError> {
        let mut bindings = Vec::new();
        loop {
            // Reject a repeated `let`/`mut` after `,` (e.g. `case Add let l, let r`)
            // with a targeted diagnostic instead of consuming `let` as a field name
            // and failing on `r` with a misleading missing-comma error.
            if !bindings.is_empty()
                && (self.check_keyword_ident(TokenKind::Sit)
                    || self.check_keyword_ident(TokenKind::Varia))
                && matches!(
                    self.peek_at(1).kind,
                    TokenKind::Ident(_) | TokenKind::Question
                )
                && self.keyword_ident_at(1) != Some(TokenKind::Ut)
            {
                self.errors.push(ParseError::from_id(
                    DiagnosticId::PatternBinderRepeatedIntroducer,
                    ParseErrorKind::Unexpected,
                    self.current_span(),
                ));
                self.advance();
            }
            // `?` is the positional name hole: this slot matches and binds nothing.
            let name = if self.check(&TokenKind::Question) {
                let span = self.advance().span;
                Ident {
                    name: self.interner.intern("?"),
                    span,
                }
            } else {
                self.parse_ident()?
            };
            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                let alias = self.parse_ident()?;
                if self.interner.resolve(name.name) == "?" {
                    self.errors.push(Self::expected_issue_error(
                        DiagnosticId::ExpectedIdentifier,
                        alias.span,
                    ));
                }
                Some(alias)
            } else {
                None
            };
            bindings.push(ExtractField { name, alias });
            // A bare following name is still a payload selection. Only the extra binder-head
            // lookahead distinguishes a second pattern, whose comma must be diagnosed by the
            // outer list rather than swallowed here as another payload separator.
            if self.check(&TokenKind::Comma) && self.comma_starts_next_pattern() {
                break;
            }
            if self.eat(&TokenKind::Comma) {
                let comma_span = self.previous_span();
                if self.check(&TokenKind::LBrace)
                    || self.check(&TokenKind::Therefore)
                    || self.check_keyword_ident(TokenKind::Ergo)
                    || self.is_keyword_key(radix_lexer::KeywordId::Cum)
                {
                    return Err(ParseError::from_id(
                        DiagnosticId::ItemListTrailingComma,
                        ParseErrorKind::Expected,
                        comma_span,
                    )
                    .with_arg("family", "item_list")
                    .with_arg("position", "pattern_bindings"));
                }
                continue;
            }
            if self.check(&TokenKind::LBrace)
                || self.check(&TokenKind::Therefore)
                || self.check_keyword_ident(TokenKind::Ergo)
                || self.is_keyword_key(radix_lexer::KeywordId::Cum)
                || self.check_keyword_ident(TokenKind::Aut)
            {
                break;
            }
            return Err(ParseError::from_id(
                DiagnosticId::ItemListMissingSeparator,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("family", "item_list")
            .with_arg("position", "pattern_bindings")
            .with_arg("expected", "comma between bindings"));
        }
        Ok(bindings)
    }

    /// Whether lookahead after the current comma is `Ident` followed by a binder head.
    ///
    /// This is only the binding-list disambiguator, not a general pattern-start test. It uses
    /// trivia-skipping reader-aware keyword identity, including refused `fixum` and `de` heads
    /// so their diagnostics remain the shared binder parser's responsibility.
    fn comma_starts_next_pattern(&self) -> bool {
        matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && matches!(
                self.keyword_ident_at(2),
                Some(TokenKind::Sit | TokenKind::Varia | TokenKind::Fixum | TokenKind::De)
            )
    }

    /// Claim a supported literal atom, or return `None` without consuming anything.
    ///
    /// Accepts integer/big-integer and floating token forms, ordinary/ASCII/octet strings, and
    /// reader-claimed booleans or NaN. A minus is accepted only before a numeric token; the
    /// returned `NegatedLiteral` retains the unnegated payload and spans both sign and number.
    /// Literal symbols are reused from the interner rather than evaluated or converted here.
    ///
    /// Unsupported heads, including a minus before a name, are left to atom classification.
    /// There is no returned error channel: NaN is retained as a literal for named semantic
    /// rejection rather than being accepted as a meaningful match value.
    fn try_parse_pattern_literal(&mut self) -> Option<Pattern> {
        // The lexer separates a numeric magnitude from its sign. Retaining the minus on the
        // pattern avoids evaluating it in the parser and preserves large magnitudes for later
        // numeric checks. A minus before any non-number must not consume that following token.
        if self.check(&TokenKind::Minus) {
            let num_span = self.peek_at(1).span;
            let literal = match self.peek_at(1).kind {
                TokenKind::Integer(n) => {
                    if let Some(&text) = self
                        .authored_int_spellings
                        .get(&(num_span.start, num_span.end))
                    {
                        Literal::IntText { value: n, text }
                    } else {
                        Literal::Int(n)
                    }
                }
                TokenKind::BigInteger(text) => Literal::BigInt(text),
                TokenKind::Infinity => Literal::Infinity,
                TokenKind::FloatText { value, text } => Literal::FloatText { value, text },
                _ => return None,
            };
            let start = self.peek().span;
            self.advance();
            let span = start.merge(self.peek().span);
            self.advance();
            return Some(Pattern::NegatedLiteral(literal, span));
        }
        match self.peek().kind {
            TokenKind::Integer(n) => {
                let span = self.peek().span;
                self.advance();
                let lit =
                    if let Some(&text) = self.authored_int_spellings.get(&(span.start, span.end)) {
                        Literal::IntText { value: n, text }
                    } else {
                        Literal::Int(n)
                    };
                Some(Pattern::Literal(lit, span))
            }
            TokenKind::BigInteger(text) => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::BigInt(text), span))
            }
            TokenKind::Infinity => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::Infinity, span))
            }
            TokenKind::FloatText { value, text } => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::FloatText { value, text }, span))
            }
            TokenKind::String(sym) => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::String(sym), span))
            }
            TokenKind::AsciiString(sym) => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::Ascii(sym), span))
            }
            TokenKind::BytesString(sym) => {
                let span = self.peek().span;
                self.advance();
                Some(Pattern::Literal(Literal::Bytes(sym), span))
            }
            // verum/falsum are claimed by spelling so boolean literals stay
            // literal patterns instead of falling through to name bindings.
            // `nihil` is classified as a type-pattern atom above.
            TokenKind::Ident(_) => {
                let literal = if self.check_keyword_ident(TokenKind::Verum) {
                    Some(Literal::Bool(true))
                } else if self.check_keyword_ident(TokenKind::Falsum) {
                    Some(Literal::Bool(false))
                } else if self.is_nan_literal_claim() {
                    // NaN must stay a literal so lowering can diagnose its impossible equality
                    // match instead of introducing a catch-all binding with this spelling.
                    Some(Literal::NaN)
                } else {
                    None
                };
                literal.map(|literal| {
                    let span = self.peek().span;
                    self.advance();
                    Pattern::Literal(literal, span)
                })
            }
            _ => None,
        }
    }

    /// Whether the current identifier claims the universal `NaN` literal without
    /// a following call parenthesis.
    ///
    /// Excluding call heads leaves a function with this spelling available to
    /// expression syntax; it does not make calls legal patterns. No identifier
    /// is consumed by this predicate.
    fn is_nan_literal_claim(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        self.interner.resolve(sym) == "NaN" && self.peek_at(1).kind != TokenKind::LParen
    }
}

#[cfg(test)]
#[path = "pattern_test.rs"]
mod tests;

#[cfg(test)]
#[path = "pattern_bind_alias_test.rs"]
mod bind_alias_tests;
