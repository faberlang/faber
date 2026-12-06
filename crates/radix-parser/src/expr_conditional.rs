//! The conditional tier: `ubi c ergo a secus b` and the retained `✓ ✗` glyphs.
//!
//! Both spellings build `ExprKind::Ternary` with one conditional-ID interval that
//! starts before the condition, so a conditional anywhere inside another, in
//! either spelling, reports `conditional_nested`. `ubi` is contextual: the tier
//! claims it only when an `aut`-tier condition is followed by `ergo`, and a
//! conditional that reached a tighter operand slot is refused with a
//! parenthesizing hint instead of being parsed as an ordinary name.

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
                .parse_or()
                .ok()
                .filter(|_| parser.check_keyword_ident(TokenKind::Ergo)))
        }))
    }

    /// Whether the current word is the `ubi` prefix at a position the call-shaped
    /// `si`/`sin` head probe has not barred.
    fn at_unbarred_ubi_prefix(&self) -> bool {
        self.ubi_prefix_barred_at != Some(self.pos) && self.check_keyword_ident(TokenKind::Ubi)
    }

    /// Refuse an ungrouped `ubi c ergo a secus b` that reached a tighter operand slot.
    ///
    /// The conditional tier claims the prefix at an expression head only. Inside a
    /// binary, unary, or `vel` operand the word falls through to the primary parser,
    /// where `ubi <condition> ergo` is an actual value conditional and needs its
    /// parentheses: `k * (ubi c ergo a secus b)`. The same local probe as the tier
    /// decides, so an ordinary name or call `ubi(x)` stays an identifier. The probe
    /// is discarded whatever it finds and is charged a nesting level, since it
    /// re-enters the binary tiers from the primary parser.
    pub(super) fn ungrouped_ubi_conditional_refusal(&mut self) -> Option<ParseError> {
        if !self.at_unbarred_ubi_prefix() {
            return None;
        }
        let span = self.current_span();
        let saved = (self.checkpoint(), self.resource_mark());
        let claimed = self
            .nested(ParseErrorKind::ExpressionInvalid, span, |parser| {
                parser.advance_keyword();
                Ok(parser.parse_or().is_ok() && parser.check_keyword_ident(TokenKind::Ergo))
            })
            .unwrap_or(false);
        self.discard(saved);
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
        if let Some(&(_, inner)) = self
            .conditionals
            .iter()
            .find(|&&(id, _)| id >= first_inner_id)
        {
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
