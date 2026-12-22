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
            self.parse_callable_purity_modifiers(DiagnosticId::ArenaOnClosure)?;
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
            // A brace-starting JSON literal is an expression; a statement block is not.
            if self.check(&TokenKind::LBrace)
                && !matches!(self.peek_at(1).kind, TokenKind::RBrace)
                && !(matches!(self.peek_at(1).kind, TokenKind::String(_))
                    && matches!(self.peek_at(2).kind, TokenKind::Colon))
            {
                return Err(self
                    .invalid_expression_error(DiagnosticId::ClosureBlockBody)
                    .with_arg("fac_body", "{ ... }"));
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

    /// Recognize an unambiguous retired head without consuming tokens.
    /// `argument` means the head starts a delimited call argument, where an
    /// enclosing statement cannot own a following `∴`. Keep lookahead bounded
    /// and do not inspect the body.
    pub(super) fn at_retired_closure_head(&self, argument: bool) -> bool {
        if self.check_keyword_ident(TokenKind::Clausura) {
            return true;
        }
        // A single name is otherwise indistinguishable from an enclosing
        // construct's expression followed by its own body marker.
        let previous = self
            .non_trivia_indices
            .partition_point(|&index| index < self.pos);
        // In a condition or guard, an assignment's right operand can be
        // followed by the enclosing body's ∴; it is not a closure head.
        let after_assignment = previous > 0
            && self.tokens[self.non_trivia_indices[previous - 1]].kind == TokenKind::Assign
            && self.block_brace_barred_at != Some(self.expression_contexts);
        // A return payload is also an expression position, rather than an
        // enclosing condition whose ∴ could belong to the surrounding construct.
        let after_return = previous > 0
            && matches!(self.tokens[self.non_trivia_indices[previous - 1]].kind,
                TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Redde))
            && self.block_brace_barred_at != Some(self.expression_contexts);
        let unambiguous_value = after_assignment || after_return || argument;
        let mut i = 0;
        let paren = self.peek_at(i).kind == TokenKind::LParen;
        if paren {
            i += 1;
        }
        let mut count = 0;
        let mut single_names = false;
        loop {
            if paren && self.peek_at(i).kind == TokenKind::RParen {
                i += 1;
                break;
            }
            let valid_slot = |kind: &TokenKind| match kind {
                TokenKind::Ident(sym) => !self.retired_head_structure_word(*sym),
                TokenKind::Underscore(_) | TokenKind::Question => true,
                _ => false,
            };
            if !valid_slot(&self.peek_at(i).kind) {
                return false;
            }
            if valid_slot(&self.peek_at(i + 1).kind) {
                if single_names {
                    return false;
                }
                i += 2;
            } else if (paren
                && matches!(
                    self.peek_at(i + 1).kind,
                    TokenKind::Comma | TokenKind::RParen
                ))
                || (!paren && unambiguous_value && count == 0)
            {
                if count > 0 && !single_names {
                    return false;
                }
                single_names = true;
                i += 1;
            } else {
                return false;
            }
            count += 1;
            if !paren {
                if single_names && unambiguous_value {
                    while i < 45
                        && self.peek_at(i).kind == TokenKind::Comma
                        && valid_slot(&self.peek_at(i + 1).kind)
                    {
                        i += 2;
                        count += 1;
                    }
                    break;
                }
                if !single_names
                    && self.peek_at(i).kind == TokenKind::Comma
                    && valid_slot(&self.peek_at(i + 1).kind)
                    && valid_slot(&self.peek_at(i + 2).kind)
                    && i < 45
                {
                    i += 1;
                    continue;
                }
                break;
            }
            match self.peek_at(i).kind {
                TokenKind::Comma => i += 1,
                TokenKind::RParen => {
                    i += 1;
                    break;
                }
                _ => return false,
            }
            if i >= 48 {
                return false;
            }
        }
        if (paren && count == 0 && !unambiguous_value) || (single_names && !unambiguous_value) {
            return false;
        }
        while i < 48
            && matches!(
                self.keyword_ident_at(i),
                Some(
                    TokenKind::Captura
                        | TokenKind::Purus
                        | TokenKind::Immutata
                        | TokenKind::Generis
                )
            )
        {
            i += 1;
        }
        // A parenthesized name list followed by a result arrow is also a
        // function type; never diagnose that ambiguous shape as a closure.
        if paren && (single_names || count == 0) && self.peek_at(i).kind == TokenKind::Arrow {
            return false;
        }
        for marker in [TokenKind::Arrow, TokenKind::ExitArrow] {
            if self.peek_at(i).kind == marker {
                i += 1;
                if !matches!(
                    self.peek_at(i).kind,
                    TokenKind::Ident(_) | TokenKind::Underscore(_)
                ) {
                    return false;
                }
                i += 1;
            }
        }
        self.peek_at(i).kind == TokenKind::Therefore
    }

    fn retired_head_structure_word(&self, sym: Symbol) -> bool {
        let source = self.interner.resolve(sym);
        if self.reader_type_latin_keys.contains_key(source)
            || self.is_latin_type_word(source)
            || radix_lexer::retired_int_type_word(source)
        {
            return false;
        }
        let Some(latin) = self.keyword_claim_key(sym) else {
            return false;
        };
        matches!(lookup_keyword_spec(latin), Some(spec) if matches!(spec.scope,
            KeywordScope::Contextual(owners) if !owners.iter().any(|o| matches!(o,
                KeywordOwner::TypeName | KeywordOwner::Constructor))))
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
