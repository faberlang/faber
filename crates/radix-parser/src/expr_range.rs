//! Implied zero-start (`exclusive`/`inclusive`) and descending two-bound (`reverse`/`retro`) range heads.

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;
use radix_lexer::{KeywordId, TokenKind};
use radix_syntax::{Expr, ExprKind};

impl Parser {
    /// Parse an implied zero-start range and its shared tail.
    ///
    /// GRAMMAR: `implied_range := ('ante' | 'usque') additive_expr ('per' additive_expr)?`.
    /// The synthesized zero has an empty source span at the range word so authored
    /// diagnostics still point at the word and HIR can verify the presentation marker.
    /// `∞` / `-∞` are refused here: unbounded zero-start loops are spelled `for ∞`.
    pub(crate) fn parse_implied_range(&mut self, tight: bool) -> Result<Expr, ParseError> {
        let word_span = self.current_span();
        let Some(kind) = self.parse_implied_range_kind() else {
            return Err(self.expected_expression_error(DiagnosticId::RangeStartRequired));
        };
        let zero_span = Span::new(word_span.start, word_span.start);
        let zero = self.zero_literal_at(zero_span);
        let expr = self.parse_range_tail(zero, Some(kind), tight, true)?;
        if let ExprKind::Range(range) = &expr.kind
            && Self::is_infinity_bound(&range.end)
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::ImpliedRangeInfinityRefused,
                ParseErrorKind::Expected,
                word_span.merge(range.end.span),
            ));
        }
        Ok(expr)
    }

    /// Parse a descending two-bound range head (`reverse a ‥ b [step k]` / `retro a … b [per k]`).
    ///
    /// GRAMMAR: `reverse_range := 'retro' additive_expr ('‥' | '…' | 'ante') additive_expr ('per' additive_expr)?`.
    /// Tight reduction heads use `unary_expr` bounds. `∞` / `-∞` bounds are refused.
    pub(crate) fn parse_reverse_range(&mut self, tight: bool) -> Result<Expr, ParseError> {
        let word_span = self.current_span();
        if !self.eat_identifier_text(KeywordId::Retro) {
            return Err(self.expected_expression_error(DiagnosticId::RangeStartRequired));
        }
        let left = self.parse_range_bound_or_unary(tight)?;
        let Some(kind) = self.parse_range_kind() else {
            return Err(self.expected_expression_error(DiagnosticId::RangeBoundRequired));
        };
        let mut expr = self.parse_range_tail(left, Some(kind), tight, false)?;
        if let ExprKind::Range(range) = &mut expr.kind {
            range.descending = true;
        }
        if let ExprKind::Range(range) = &expr.kind
            && (Self::is_infinity_bound(&range.start) || Self::is_infinity_bound(&range.end))
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::ImpliedRangeInfinityRefused,
                ParseErrorKind::Expected,
                word_span.merge(range.end.span),
            ));
        }
        Ok(expr)
    }

    /// Whether a contextual `retro` (`reverse`) range head starts at the cursor.
    pub(crate) fn starts_reverse_range(&self) -> bool {
        self.is_keyword_key(KeywordId::Retro) && self.peek_at_one_starts_range_operand()
    }

    fn peek_at_one_starts_range_operand(&self) -> bool {
        let kind = &self.peek_at(1).kind;
        // The first bound can itself be an identifier named `reverse` (`retro`).
        matches!(kind, TokenKind::Ident(sym) if self.keyword_claim_id(*sym) == Some(KeywordId::Retro))
            || (Self::can_start_expression(kind) && self.peek_at_one_starts_prefix_operand())
    }
}
