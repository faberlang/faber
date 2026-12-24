//! The conditional tier: `ubi c ergo a secus b` and the retained `✓ ✗` glyphs.
//!
//! Both spellings build `ExprKind::Ternary` with one conditional-ID interval that
//! starts before the condition, so a conditional anywhere inside another, in
//! either spelling, reports `conditional_nested`. `ubi` is contextual: the tier
//! claims it only when an `aut`-tier condition is followed by `ergo`. A
//! conditional that reached a tighter operand slot needs parentheses, but an
//! ordinary call may also be followed by a delimiter owned by its enclosing head.

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Span, TokenKind};
use radix_syntax::*;

impl Parser {
    /// Parse the conditional tier.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   ternary := 'ubi' or 'ergo' expression 'secus' ternary
    ///            | or ['✓' expression '✗' ternary]
    /// ```
    ///
    /// `ubi c ergo a secus b` (en `when c then a else b`) is the canonical value
    /// conditional; `c ✓ a ✗ b` is the retained glyph spelling, the same in every
    /// locale. A conditional anywhere inside another is rejected with
    /// `conditional_nested`. The else branch still recurses through this tier so a
    /// chained `secus ubi …` or `✗ d ✓ …` reaches that diagnostic instead of leaving
    /// tokens behind. The retired `? :` and `sic … secus` spellings get migration
    /// diagnostics; `sic` is recognized by identifier text rather than by a current
    /// keyword identity.
    ///
    /// `ubi` is contextual, not reserved: the prefix is claimed only when an `aut`-tier
    /// condition is followed immediately by `ergo`. Otherwise the speculative parse is
    /// discarded and the word is an ordinary identifier, so `when(x)` stays a call.
    pub(super) fn parse_ternary(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let first_inner_id = self.next_node_id;
        if let Some(cond) = self.parse_ubi_condition()? {
            self.expect_keyword_ident(TokenKind::Ergo)?;
            return self.parse_conditional_tail(cond, start, first_inner_id, true);
        }
        let cond = self.parse_or()?;

        if self.eat(&TokenKind::Check) {
            return self.parse_conditional_tail(cond, start, first_inner_id, false);
        }
        if self.check(&TokenKind::Question) {
            return Err(
                self.invalid_expression_error(DiagnosticId::ConditionalQuestionColonRemoved)
            );
        }
        if self.at_retired_sic_conditional() {
            return Err(self.invalid_expression_error(DiagnosticId::ConditionalSicRemoved));
        }

        Ok(cond)
    }

    /// Whether the current word is the retired `sic` of `c sic a secus b`.
    ///
    /// `sic` is not in the keyword registry, so it is recognized by identifier
    /// text, in the spelling each reader pack gave it. The shape guard keeps a
    /// variable that happens to be named `sic` legal: the word must sit on the
    /// operand's line and be followed by a token that starts a value.
    fn at_retired_sic_conditional(&self) -> bool {
        // Retain the former reader spellings for a targeted migration error.
        const RETIRED_SIC_SPELLINGS: [&str; 8] =
            ["sic", "yields", "乃", "如此", "thế", "فإذا", "ऐसा", "เช่นนั้น"];
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        RETIRED_SIC_SPELLINGS.contains(&self.interner.resolve(sym))
            && !self.raw_newline_before_next_word()
            && Self::can_start_expression(&self.peek_at(1).kind)
    }

    /// Whether a depth-0 `:` follows a `?ident` optional-member candidate.
    ///
    /// Used by `at_optional_member` so complex then-branches (`c ? a.b : d`,
    /// `c ? a() : b`) stay on this tier for `E0383`. Nested colons inside
    /// calls/indexes/braces do not trigger; a same-level comma or unmatched
    /// closer ends the probe. A depth-0 newline also ends it unless the next
    /// token continues the then-branch, so a later `ratio<g: f32>` binding
    /// cannot claim a finished `a?b`. Newlines at depth > 0 stay open for
    /// `c ? a.b(\n x\n) : d`.
    pub(super) fn retired_question_colon_ahead(&self) -> bool {
        let mut i = 2usize;
        let mut depth = 0usize;
        loop {
            if depth == 0
                && !self.same_line_between_offsets(i - 1, i)
                && !Self::continues_retired_ternary_then(&self.peek_at(i).kind)
            {
                return false;
            }
            match self.peek_at(i).kind {
                TokenKind::Eof | TokenKind::Semicolon => return false,
                TokenKind::Colon if depth == 0 => return true,
                TokenKind::Comma if depth == 0 => return false,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace if depth == 0 => {
                    return false;
                }
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => depth -= 1,
                _ => {}
            }
            i += 1;
        }
    }

    /// Tokens that may legally continue a retired ternary then-branch after a
    /// depth-0 newline (`c ? a.b\n: d`, `c ? a\n+ b : d`).
    fn continues_retired_ternary_then(kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Colon
                | TokenKind::Dot
                | TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Obelus
                | TokenKind::Percent
                | TokenKind::MiddleDot
                | TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::MiddleDot,
                    ..
                }
                | TokenKind::Cross
                | TokenKind::CircledTimes
                | TokenKind::CircledDot
                | TokenKind::CircledDivide
                | TokenKind::Plus
                | TokenKind::Minus
        )
    }

    /// Try the `ubi` prefix head: consume `ubi`, parse the `aut`-tier condition, and
    /// keep it only when `ergo` follows immediately.
    ///
    /// `None` discards the attempt and leaves the word for an ordinary identifier
    /// parse, so `print when(x)` followed by another statement never scans ahead for a
    /// `then`; the probe ends at the first token after the condition. The discarded
    /// work drops its diagnostics, nodes, conditional entries, fold charges, and
    /// budget state. A failed condition parse also falls back: the ordinary parse
    /// reports the same defect.
    fn parse_ubi_condition(&mut self) -> Result<Option<Expr>, ParseError> {
        if !self.at_unbarred_ubi_prefix() {
            return Ok(None);
        }
        Ok(self.speculate(|parser| {
            parser.advance_keyword();
            Ok(parser
                .parse_or_before_ergo()
                .ok()
                .filter(|_| parser.check_keyword_ident(TokenKind::Ergo)))
        }))
    }

    /// A call-shaped operand may end immediately before the condition's own
    /// separator, as in `ubi a et ubi(b) ergo x secus y`. Arguments and groups
    /// can still contain a prefix conditional, at a deeper expression depth.
    fn parse_or_before_ergo(&mut self) -> Result<Expr, ParseError> {
        self.with_conditional_calls_preferred(self.expression_contexts, Self::parse_or)
    }

    pub(crate) fn with_conditional_calls_preferred<T>(
        &mut self,
        depth: u32,
        parse: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let previous = self.conditional_calls_preferred_at.replace(depth);
        let result = parse(self);
        self.conditional_calls_preferred_at = previous;
        result
    }

    pub(crate) fn conditional_start_is_call_shaped(&self) -> bool {
        self.check_keyword_ident(TokenKind::Ubi) && self.peek_at(1).kind == TokenKind::LParen
    }

    fn at_unbarred_ubi_prefix(&self) -> bool {
        self.check_keyword_ident(TokenKind::Ubi)
            && !(self.conditional_calls_preferred_at == Some(self.expression_contexts)
                && self.peek_at(1).kind == TokenKind::LParen)
    }

    /// Recognize an actual prefix conditional before asking for parentheses.
    /// A `then` after an ordinary call may belong to the enclosing construct,
    /// so don't diagnose the word based on the separator alone.
    pub(super) fn ungrouped_ubi_conditional_refusal(&mut self) -> Option<ParseError> {
        if !self.at_unbarred_ubi_prefix() {
            return None;
        }
        let span = self.current_span();
        let saved = self.speculation_mark();
        let result = self.nested(ParseErrorKind::ExpressionInvalid, span, |parser| {
            let first_inner_id = parser.next_node_id;
            parser.advance_keyword();
            let condition = parser.parse_or_before_ergo()?;
            parser.expect_keyword_ident(TokenKind::Ergo)?;
            parser.parse_conditional_tail(condition, span, first_inner_id, true)
        });
        self.discard(saved);
        let claimed = result.is_ok()
            || result
                .is_err_and(|error| error.diagnostic_id == Some(DiagnosticId::ConditionalNested));
        claimed.then(|| {
            ParseError::from_id(
                DiagnosticId::ConditionalUngrouped,
                ParseErrorKind::ExpressionInvalid,
                span,
            )
        })
    }

    /// Finish the then and else arms with the cursor immediately after `ergo` or `✓`.
    ///
    /// `prefix` selects the `secus` word over the `✗` glyph as the else marker.
    /// `first_inner_id` is the allocation counter from before parsing `cond`.
    /// Conditional entries at or above it identify nesting in any branch or the
    /// condition itself; refusal points to that inner conditional's span. The
    /// node is recorded only after this check. Kept out of line to reduce the
    /// stack frame of the recursive conditional tier.
    #[inline(never)]
    fn parse_conditional_tail(
        &mut self,
        cond: Expr,
        start: Span,
        first_inner_id: NodeId,
        prefix: bool,
    ) -> Result<Expr, ParseError> {
        let then = Box::new(self.parse_expression()?);
        if prefix {
            self.expect_keyword_ident(TokenKind::Secus)?;
        } else {
            self.expect_issue(&TokenKind::Ballot, DiagnosticId::ConditionalElseMarker)?;
        }
        let else_span = self.current_span();
        let else_ = Box::new(self.nested(
            ParseErrorKind::ExpressionInvalid,
            else_span,
            Self::parse_ternary,
        )?);
        // IDs are strictly increasing, including after restore removes the
        // discarded suffix. Find the same earliest inner conditional without
        // scanning the history of independent conditionals.
        let index = self.conditionals.partition_point(|&(id, _)| {
            #[cfg(test)]
            {
                self.conditional_lookup_inspections += 1;
            }
            id < first_inner_id
        });
        if let Some(&(_, inner)) = self.conditionals.get(index) {
            return Err(ParseError::from_id(
                DiagnosticId::ConditionalNested,
                ParseErrorKind::ExpressionInvalid,
                inner,
            ));
        }
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        self.conditionals.push((id, span));
        Ok(Expr {
            id,
            kind: ExprKind::Ternary(TernaryExpr {
                cond: Box::new(cond),
                then,
                else_,
            }),
            span,
        })
    }
}
