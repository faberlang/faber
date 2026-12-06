//! Closure expression parsing.

use super::*;

impl Parser {
    /// Parse an anonymous function expression and its callable-local body.
    pub(super) fn parse_anonymous_fn_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Functio)?;
        self.expect_issue(&TokenKind::LParen, DiagnosticId::ClosureParametersEnd)?;
        let params = self.parse_closure_param_list_until(&TokenKind::RParen)?;
        self.expect_issue(&TokenKind::RParen, DiagnosticId::ClosureParametersEnd)?;
        let (is_capturing, is_pure, is_readonly, is_static) =
            self.parse_callable_purity_modifiers()?;
        let (ret, err) = self.parse_optional_closure_signature()?;
        let body = if self.check(&TokenKind::LBrace) {
            ClosureBody::Block(self.parse_block()?)
        } else if self.check_keyword_ident(TokenKind::Ergo) {
            let start = self.advance().span;
            let stmt = self.parse_stmt()?;
            let span = start.merge(stmt.span);
            ClosureBody::Then(BlockStmt {
                statements: vec![stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span,
            })
        } else if self.eat(&TokenKind::Therefore) {
            if self.at_retired_closure_do_wrapper() {
                return Err(self
                    .invalid_expression_error(DiagnosticId::ClosureDoWrapperRetired)
                    .with_arg("do", self.keyword_surface(radix_lexer::KeywordId::Fac)));
            }
            ClosureBody::Expr(Box::new(self.parse_expression()?))
        } else {
            return Err(self.expected_expression_error(DiagnosticId::ClosureBodyStart));
        };
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Closure(Box::new(ClosureExpr {
                params,
                is_capturing,
                is_pure,
                is_readonly,
                is_static,
                ret,
                err,
                body,
            })),
            span,
        })
    }

    /// Recognize a formerly valid `∴ fac` wrapper without claiming ordinary calls.
    fn at_retired_closure_do_wrapper(&self) -> bool {
        if !self.check_keyword_ident(TokenKind::Fac) {
            return false;
        }
        let mut offset = 1;
        while matches!(
            self.keyword_ident_at(offset),
            Some(
                TokenKind::Omnia
                    | TokenKind::Gregatim
                    | TokenKind::Machina
                    | TokenKind::Idonea
                    | TokenKind::Purus
                    | TokenKind::Immutata
                    | TokenKind::Generis
            )
        ) {
            offset += 1;
        }
        self.peek_at(offset).kind == TokenKind::LBrace
    }

    /// Parse a keyword-introduced closure with typed parameters and a required body.
    ///
    /// The cursor is on `clausura`. Parameters are comma-separated; an immediate
    /// arrow, colon, or brace allows an empty list. An expression body follows `:`;
    /// a block body owns its braces through `parse_block`. Missing body/type/name
    /// syntax is returned as a parse error, not speculative fallback.
    pub(super) fn parse_closure_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Clausura)?;

        let mut params = Vec::new();
        loop {
            if self.check(&TokenKind::Arrow)
                || self.check(&TokenKind::Colon)
                || self.check(&TokenKind::LBrace)
                || self.check_keyword_ident(TokenKind::Captura)
                || self.check_keyword_ident(TokenKind::Purus)
                || self.check_keyword_ident(TokenKind::Immutata)
                || self.check_keyword_ident(TokenKind::Generis)
                || self.at_retired_liber_modifier()
            {
                break;
            }

            params.push(self.parse_closure_param()?);

            if self.check_keyword_ident(TokenKind::Captura)
                || self.check_keyword_ident(TokenKind::Purus)
                || self.check_keyword_ident(TokenKind::Immutata)
                || self.check_keyword_ident(TokenKind::Generis)
                || self.at_retired_liber_modifier()
            {
                break;
            }

            if !self.consume_item_separator_before(
                &[TokenKind::Arrow, TokenKind::Colon, TokenKind::LBrace],
                "closure_parameters",
            )? {
                break;
            }
        }

        let (is_capturing, is_pure, is_readonly, is_static) =
            self.parse_callable_purity_modifiers()?;
        let (ret, err) = self.parse_optional_closure_signature()?;

        let body = if self.eat(&TokenKind::Colon) {
            ClosureBody::Expr(Box::new(self.parse_expression()?))
        } else if self.check(&TokenKind::LBrace) {
            ClosureBody::Block(self.parse_block()?)
        } else {
            return Err(self.expected_expression_error(DiagnosticId::ClosureBodyStart));
        };

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Closure(Box::new(ClosureExpr {
                params,
                is_capturing,
                is_pure,
                is_readonly,
                is_static,
                ret,
                err,
                body,
            })),
            span,
        })
    }

    /// Speculatively parse the compact closure form without stealing ordinary expressions.
    ///
    /// Compact closure syntax overlaps with parenthesized expressions and
    /// type-first expression starts. Failed speculation rolls back parser
    /// position and node allocation unless `∴` was consumed, in which case
    /// the user clearly wrote a closure and should receive its real error.
    /// Wrong-context `ergo`/`∴` and duplicate-modifier errors are committed even
    /// before a body marker. `Ok(None)` means no candidate or a rolled-back
    /// failure, not a malformed closure already committed by one of these tests.
    /// Rollback does not refund resource budgets or undo interning.
    pub(super) fn try_parse_compact_closure_expr(&mut self) -> Result<Option<Expr>, ParseError> {
        if !self.can_start_compact_closure() {
            return Ok(None);
        }

        let saved_pos = self.pos;
        let saved = self.checkpoint();
        match self.parse_compact_closure_expr() {
            Ok(expr) => Ok(Some(expr)),
            Err(err)
                if matches!(
                    err.kind,
                    ParseErrorKind::ErgoWrongContext
                        | ParseErrorKind::ThereforeWrongContext
                        | ParseErrorKind::ModifierDuplicate
                ) || err.diagnostic_id == Some(DiagnosticId::ModifierLiberRetired)
                    || self.tokens[saved_pos..self.pos]
                        .iter()
                        .any(|token| token.kind == TokenKind::Therefore) =>
            {
                Err(err)
            }
            Err(_) => {
                self.restore(saved);
                Ok(None)
            }
        }
    }

    /// Identify contextual keywords with no type-name or constructor owner.
    ///
    /// Such words are structural for compact-closure lookahead. Ordinary names,
    /// unclaimed spellings, and type/constructor-owned words remain candidates;
    /// this is a speculation filter, not a full parameter-validity check.
    fn ident_is_structure_keyword(&self, sym: Symbol) -> bool {
        let Some(latin) = self.keyword_claim_key(sym) else {
            // Undeclared under a pack-authoritative surface: an ordinary
            // identifier is expression material, never structure.
            return false;
        };
        matches!(
            lookup_keyword_spec(latin),
            Some(spec)
                if matches!(
                    spec.scope,
                    KeywordScope::Contextual(owners)
                        if !owners.iter().any(|o| matches!(
                            o,
                            KeywordOwner::TypeName | KeywordOwner::Constructor
                        ))
                )
        )
    }

    /// Filter ambiguous compact-closure starts before attempting a speculative parse.
    ///
    /// Parentheses always qualify. Other candidates need plausible type/name or
    /// parameter-mode/name slots. This cheap test intentionally admits false
    /// positives; `try_parse_compact_closure_expr` decides whether to commit.
    fn can_start_compact_closure(&self) -> bool {
        // A tokenless keyword in a param slot is grammar structure (e.g. a
        // control-flow word following a value), not closure-param material.
        // Without this exclusion the speculation would consume `value ceterum`
        // as a closure param pair and then hard-fail on the `ergo`
        // wrong-context rejection, which is intentionally not rolled back.
        let second_slot = |kind: &TokenKind| match kind {
            TokenKind::Underscore(_) | TokenKind::Tag | TokenKind::Question => true,
            TokenKind::Ident(sym) => !self.ident_is_structure_keyword(*sym),
            _ => false,
        };
        match self.peek().kind {
            TokenKind::LParen => true,
            TokenKind::Underscore(_) => second_slot(&self.peek_at(1).kind),
            TokenKind::Ident(sym) => {
                // Parameter-mode words are claimed by their registry owner;
                // a mode marker in the first slot allows a following name
                // to remain a compact-closure candidate.
                let is_param_mode = self.check_keyword_in_owner(KeywordOwner::ParameterMode);
                if is_param_mode {
                    match self.peek_at(1).kind {
                        TokenKind::Ident(name) => !self.ident_is_structure_keyword(name),
                        TokenKind::Underscore(_) | TokenKind::Question => true,
                        _ => false,
                    }
                } else {
                    !self.ident_is_structure_keyword(sym) && second_slot(&self.peek_at(1).kind)
                }
            }
            _ => false,
        }
    }

    /// Parse typed parameter(s), optional result types, `∴`, and a compact closure body.
    ///
    /// Parentheses permit multiple or zero parameters; otherwise exactly one is
    /// parsed. The caller owns speculation and rollback. `ergo` in place of `∴`
    /// returns a wrong-context error that the speculative caller must preserve.
    fn parse_compact_closure_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let params = if self.eat(&TokenKind::LParen) {
            let params = self.parse_closure_param_list_until(&TokenKind::RParen)?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::ClosureParametersEnd)?;
            params
        } else {
            vec![self.parse_closure_param()?]
        };

        let (is_capturing, is_pure, is_readonly, is_static) =
            self.parse_callable_purity_modifiers()?;
        let (ret, err) = self.parse_optional_closure_signature()?;
        if self.check_keyword_ident(TokenKind::Ergo) {
            return Err(ParseError::from_id(
                DiagnosticId::ThenWrongContext,
                ParseErrorKind::ErgoWrongContext,
                self.current_span(),
            ));
        }
        self.expect_issue(&TokenKind::Therefore, DiagnosticId::ClosureBodyMarker)?;
        let body = self.parse_compact_closure_body()?;

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Closure(Box::new(ClosureExpr {
                params,
                is_capturing,
                is_pure,
                is_readonly,
                is_static,
                ret,
                err,
                body,
            })),
            span,
        })
    }

    /// Read zero or more comma-separated closure parameters, leaving `end` unconsumed.
    ///
    /// EOF also stops the loop; the caller must still require its closing token.
    /// Missing/trailing separators and invalid type/name pairs are errors.
    fn parse_closure_param_list_until(
        &mut self,
        end: &TokenKind,
    ) -> Result<Vec<ClosureParam>, ParseError> {
        let mut params = Vec::new();
        while !self.check(end) && !self.is_at_end() {
            params.push(self.parse_closure_param()?);
            if !self.consume_item_separator(end, "closure_parameters")? {
                break;
            }
        }
        Ok(params)
    }

    /// Parse a type-first closure parameter and preserve its complete source span.
    ///
    /// No inferred parameter type or name is synthesized; any hole must be part
    /// of the type grammar. Duplicate parameter names are not checked here.
    fn parse_closure_param(&mut self) -> Result<ClosureParam, ParseError> {
        let param_start = self.current_span();
        let ty = self.parse_type_before_name()?;
        let name = if self.check(&TokenKind::Question) {
            let span = self.advance().span;
            Ident {
                name: self.interner.intern("?"),
                span,
            }
        } else {
            self.parse_ident()?
        };
        if self.interner.resolve(name.name) == "?" && ty.mode.is_some() {
            self.errors.push(Self::expected_issue_error(
                DiagnosticId::ExpectedIdentifier,
                name.span,
            ));
        }
        let span = param_start.merge(self.previous_span());
        Ok(ClosureParam { ty, name, span })
    }
}
