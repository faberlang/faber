//! Targeted recovery for C-family spellings and the retired writable-local word.
//!
//! These methods extend the shared `Parser`. They live outside the primary declaration and
//! expression modules so those stay within the tracked-file size gate. Recovery records a named
//! diagnostic and still constructs assignment, range, or binding syntax so the enclosing loop can
//! continue without cascading errors. No file I/O, evaluation, or semantic resolution happens here.

use super::decl::RETIRED_VAR_WORDS;
use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Span, TokenKind};
#[allow(clippy::wildcard_imports)]
use radix_syntax::*;

impl Parser {
    /// Report `=` where a binding initializer expects `←` and still parse the
    /// initializer so the declaration recovers without cascading.
    pub(super) fn parse_ascii_eq_initializer(&mut self) -> Result<Expr, ParseError> {
        let eq_span = self.current_span();
        self.errors.push(ParseError::from_id(
            DiagnosticId::AssignmentAsciiEq,
            ParseErrorKind::DeclarationInvalid,
            eq_span,
        ));
        self.advance();
        self.parse_expression()
    }

    /// Whether the current word is a retired writable-local word opening a
    /// declaration: the word is not a keyword of the active pack, and on the
    /// same line either a typed declaration head (`var int x …`, `var _ x …`)
    /// or an untyped binding head (`var x ← …`, `var x = …`, `var x: T ← …`)
    /// follows.
    pub(super) fn at_retired_var_decl(&self) -> bool {
        if self.keyword_ident_at(0).is_some() {
            return false;
        }
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if !RETIRED_VAR_WORDS.contains(&self.interner.resolve(sym)) {
            return false;
        }
        if self.raw_newline_between_words(0, 1) {
            return false;
        }
        // An infix word (`et` / `aut` / `vel`, any pack spelling) continues the
        // name as an expression statement. Keyword identity decides that so the
        // retired-declaration head does not claim `var and true`.
        let infix_continuation = matches!(
            self.keyword_ident_at(1),
            Some(TokenKind::Vel | TokenKind::Et | TokenKind::Aut)
        );
        let typed_head = !infix_continuation
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Ident(_) | TokenKind::Underscore(_)
            )
            && matches!(
                self.peek_at(2).kind,
                TokenKind::Ident(_)
                    | TokenKind::Underscore(_)
                    | TokenKind::LtAscii
                    | TokenKind::LBracket
                    | TokenKind::Cup
            );
        let untyped_head = matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && matches!(
                self.peek_at(2).kind,
                TokenKind::Assign
                    | TokenKind::Eq
                    | TokenKind::ConversioAssign
                    | TokenKind::ConversioShapedAssign
                    | TokenKind::AwaitAssign
                    | TokenKind::Colon
            );
        typed_head || untyped_head
    }

    /// Diagnose the retired writable-local word (`PARSE010 var_retired`, args
    /// `keyword` as written and `name`) and parse the declaration whole as the
    /// `mut` binding it was.
    pub(super) fn parse_retired_var_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        let keyword_span = self.current_span();
        self.advance();
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Assign
                    | TokenKind::Eq
                    | TokenKind::ConversioAssign
                    | TokenKind::ConversioShapedAssign
                    | TokenKind::AwaitAssign
                    | TokenKind::Colon
            )
        {
            let ident = self.parse_ident()?;
            let name = self.interner.resolve(ident.name).to_owned();
            let ty = if self.eat(&TokenKind::Colon) {
                Some(self.parse_type()?)
            } else {
                Some(TypeExpr {
                    nullable: false,
                    mode: None,
                    kind: TypeExprKind::Infer,
                    builtin_head: None,
                    span: ident.span,
                    form: TypeFormLevel::LONG,
                    iuncta_label: None,
                })
            };
            let init = if self.eat(&TokenKind::Assign)
                || self.eat(&TokenKind::Eq)
                || self.eat(&TokenKind::AwaitAssign)
                || self.eat(&TokenKind::ConversioAssign)
                || self.eat(&TokenKind::ConversioShapedAssign)
            {
                Some(Box::new(self.parse_expression()?))
            } else {
                None
            };
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::VarRetired,
                    ParseErrorKind::DeclarationInvalid,
                    keyword_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", name),
            );
            return Ok(StmtKind::Var(VarDecl {
                mutability: AstMutability::Mutable,
                await_form: None,
                ty,
                binding: BindingPattern::Ident(ident),
                init,
                compile_time: false,
            }));
        }
        // A single `=` is the retired ASCII initializer, not a compile-time fact.
        // Consuming it keeps the typed binding and lets the next statement parse.
        // `mut T x = e` still rejects through `parse_var_decl` (E0325).
        let stmt = self.parse_var_decl_rest(AstMutability::Mutable, keyword.clone(), true, true)?;
        let name = match &stmt {
            StmtKind::Var(decl) => match &decl.binding {
                BindingPattern::Ident(ident) => self.interner.resolve(ident.name).to_owned(),
                _ => "_".to_owned(),
            },
            _ => "_".to_owned(),
        };
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::VarRetired,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword)
            .with_arg("name", name),
        );
        Ok(stmt)
    }

    /// Continue from an expression place or typed declaration binding.
    /// Without an operator, return `target` unchanged. `←` accepts `copy`;
    /// `↤` and `↞` accept `via` and `⊥`. All three associate right.
    /// Expressions defer place validity to semantic analysis.
    ///
    /// # Errors
    ///
    /// Operand, hint, budget and recovery errors do not roll back the tail.
    pub(super) fn parse_assignment_tail(
        &mut self,
        target: Expr,
        start: Span,
    ) -> Result<Expr, ParseError> {
        if let Some((operator, op_str)) = self.compound_assign_pair() {
            let op_span = self.current_span().merge(self.peek_at(1).span);
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::CompoundAssignUnsupported,
                    ParseErrorKind::ExpressionInvalid,
                    op_span,
                )
                .with_arg("operator", operator)
                .with_arg("op", op_str),
            );
            self.advance();
            self.advance();
            let value = Box::new(self.nested(
                ParseErrorKind::ExpressionInvalid,
                self.current_span(),
                Self::parse_assignment,
            )?);
            let span = start.merge(self.previous_span());
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Assign(AssignExpr {
                    op: AssignOp::Assign,
                    target: Box::new(target),
                    value,
                    value_marker: None,
                    recovery: None,
                    via: None,
                }),
                span,
            });
        }

        if self.check(&TokenKind::Eq) && !self.eq_ascii_pair() {
            let eq_span = self.current_span();
            self.errors.push(ParseError::from_id(
                DiagnosticId::AssignmentAsciiEq,
                ParseErrorKind::ExpressionInvalid,
                eq_span,
            ));
            self.advance();
            let value = Box::new(self.nested(
                ParseErrorKind::ExpressionInvalid,
                self.current_span(),
                Self::parse_assignment,
            )?);
            let span = start.merge(self.previous_span());
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Assign(AssignExpr {
                    op: AssignOp::Assign,
                    target: Box::new(target),
                    value,
                    value_marker: None,
                    recovery: None,
                    via: None,
                }),
                span,
            });
        }

        let op = match self.peek().kind {
            TokenKind::Assign => AssignOp::Assign,
            TokenKind::ConversioAssign => AssignOp::ConversionAssign,
            TokenKind::ConversioShapedAssign => {
                let operator_span = self.peek().span;
                self.shaped_operator_spans.push(operator_span);
                AssignOp::ShapedConversionAssign(operator_span)
            }
            _ => return Ok(target),
        };

        self.advance();
        let is_conversion = !matches!(op, AssignOp::Assign);
        let value_marker = if matches!(op, AssignOp::Assign) {
            self.parse_value_marker(Some(TypeMode::Copy))
        } else {
            None
        };
        let parse_value: fn(&mut Self) -> Result<Expr, ParseError> = if is_conversion {
            Self::parse_assignment_open
        } else {
            Self::parse_assignment
        };
        let previous_allows_via = self.conversion_rhs_allows_via_at;
        if is_conversion {
            self.conversion_rhs_allows_via_at = Some(self.expression_contexts);
        }
        let value_result = self.nested(
            ParseErrorKind::ExpressionInvalid,
            self.current_span(),
            parse_value,
        );
        self.conversion_rhs_allows_via_at = previous_allows_via;
        let value = Box::new(value_result?);

        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let via = if is_conversion {
            self.parse_policy_clause()?
        } else {
            None
        };
        if via.is_some() && self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let recovery = if is_conversion {
            self.parse_inline_default()?
        } else {
            None
        };

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Assign(AssignExpr {
                op,
                target: Box::new(target),
                value,
                value_marker,
                recovery,
                via,
            }),
            span,
        })
    }

    /// Whether the cursor holds two adjacent ASCII `=` tokens (`==`).
    pub(super) fn eq_ascii_pair(&self) -> bool {
        self.check(&TokenKind::Eq)
            && self.peek_at(1).kind == TokenKind::Eq
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Whether the cursor holds an adjacent ASCII compound assignment (`+=`, `-=`, `*=`, `/=`, `%=`).
    pub(super) fn compound_assign_pair(&self) -> Option<(&'static str, &'static str)> {
        if self.peek_at(1).kind != TokenKind::Eq
            || self.peek_at(1).span.start != self.peek().span.end
        {
            return None;
        }
        match self.peek().kind {
            TokenKind::Plus => Some(("+=", "+")),
            TokenKind::Minus => Some(("-=", "-")),
            TokenKind::Star => Some(("*=", "*")),
            TokenKind::Slash => Some(("/=", "/")),
            TokenKind::Percent => Some(("%=", "%")),
            _ => None,
        }
    }

    /// Whether the cursor holds two adjacent ASCII `.` tokens (`..`).
    pub(super) fn at_ascii_range_dots(&self) -> bool {
        self.check(&TokenKind::Dot)
            && self.peek_at(1).kind == TokenKind::Dot
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Consume the infix range glyph at the cursor, if any: `‥` exclusive,
    /// `…` inclusive. Shared by full range literals and the `vel` fallback
    /// interval so both accept the same glyph spellings. `None` leaves the
    /// cursor untouched; this helper never parses or validates either bound.
    pub(super) fn parse_range_kind(&mut self) -> Option<RangeKind> {
        if self.check(&TokenKind::DotDot) {
            self.advance();
            Some(RangeKind::Exclusive)
        } else if self.check(&TokenKind::Ellipsis) {
            self.advance();
            Some(RangeKind::Inclusive)
        } else if self.at_ascii_range_dots() {
            let third_adjacent = self.peek_at(2).span.start == self.peek_at(1).span.end;
            let (operator, glyph, kind, tokens) =
                if third_adjacent && self.peek_at(2).kind == TokenKind::Dot {
                    ("...", "…", RangeKind::Inclusive, 3)
                } else if third_adjacent && self.peek_at(2).kind == TokenKind::Eq {
                    ("..=", "…", RangeKind::Inclusive, 3)
                } else {
                    ("..", "‥", RangeKind::Exclusive, 2)
                };
            let span = self.current_span().merge(self.peek_at(tokens - 1).span);
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RangeAsciiRetired,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                )
                .with_arg("operator", operator)
                .with_arg("glyph", glyph),
            );
            for _ in 0..tokens {
                self.advance();
            }
            Some(kind)
        } else {
            None
        }
    }
}
