//! Declaration parsing: blocks.

use super::*;

impl Parser {
    // BLOCKS AND GENERIC PARAMETERS

    /// Parse a statement block and recover within its brace boundary.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// block := '{' statement* '}'
    /// ```
    ///
    /// Block recovery passes `stop_at_rbrace = true` so a bad inner statement can
    /// be skipped without consuming the `}` that returns control to the caller.
    ///
    /// Nested blocks re-enter here through `parse_stmt`, so the depth budget is
    /// charged at this entry point. Enter on `{`; success normally consumes the matching `}` and
    /// returns statements plus trailing boundary trivia, including an empty block when applicable.
    /// A parsed function/type declaration is diagnosed and omitted from the block's statements.
    ///
    /// # Errors
    ///
    /// Returns missing-delimiter or nesting-budget errors. Inner statement errors instead append
    /// diagnostics and synchronize at the next statement or this block's `}`. If an inner parse
    /// spends a budget, the block returns its partial statements with empty end trivia and no
    /// further closing-brace requirement. `Ok` therefore does not prove the source block was valid.
    pub(crate) fn parse_block(&mut self) -> Result<BlockStmt, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::StatementInvalid, start, |parser| {
            let saved_paren_depth = parser.paren_expr_depth;
            parser.paren_expr_depth = 0;
            let result = parser.parse_block_body(start);
            parser.paren_expr_depth = saved_paren_depth;
            result
        })
    }

    /// Parse a block beneath the entry guard, using `start` for normal or partial-block spans.
    pub(super) fn parse_block_body(&mut self, start: Span) -> Result<BlockStmt, ParseError> {
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::BlockStart)?;
        let opener_comment = self.parse_inline_comment();

        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            match self.parse_stmt() {
                // Functions and type declarations are top-level. The declaration is parsed
                // whole so recovery resumes after it, then dropped with a
                // named diagnostic instead of reaching lowering.
                Ok(stmt) if is_top_level_only_declaration(&stmt.kind) => {
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::DeclarationNotTopLevel,
                        ParseErrorKind::DeclarationInvalid,
                        stmt.span,
                    ));
                }
                Ok(stmt) => stmts.push(stmt),
                Err(e) => {
                    self.errors.push(e);
                    self.synchronize(true);
                }
            }
        }

        // A spent budget leaves the rest of this block unparsed: close the block
        // positionally instead of adding one "expected '}'" per enclosing level
        // to the single budget diagnostic that already stops the parse.
        if self.budget_exhausted {
            let span = start.merge(self.previous_span());
            return Ok(BlockStmt {
                statements: stmts,
                end_trivia: Vec::new(),
                opener_comment,
                span,
            });
        }

        // Trivia immediately before the consuming `}` has no following
        // statement; retain it on the block-end boundary so the post-parse
        // completeness check can claim it.
        let end_trivia = self.parse_block_end_trivia();

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::BlockEnd)?;

        let span = start.merge(self.previous_span());
        Ok(BlockStmt {
            statements: stmts,
            end_trivia,
            opener_comment,
            span,
        })
    }

    /// Parse an optional angle-bracket generic parameter list.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// generic-params       := '<' generic-param (',' generic-param)* '>'
    /// generic-param        := ident generic-bound? generic-type-default?
    ///                        | `magnitudo` ident generic-size-default?
    ///                        | `via` ident generic-policy-default?
    /// generic-bound        := `implet` contract-ref ('∩' contract-ref)*
    /// contract-ref         := ident ('<' type (',' type)* '>')?
    /// generic-type-default := '=' type
    /// generic-size-default := '=' NATURAL
    /// generic-policy-default := '=' ident
    /// ```
    ///
    /// Type parameters (`T`) precede size parameters (`magnitudo N`). A
    /// default is a declaration-time fact spelled with `=`; once one parameter
    /// defaults, every later parameter must default so positional generic
    /// application stays unambiguous. The runtime optional-value spelling
    /// `vel` (localized `coalesce`) is rejected in this position. Absence of `<` returns an empty
    /// vector without consuming anything; a written list must have an entry. `default == None`
    /// means no authored default, and empty `bounds` means no authored constraints. Separator,
    /// ordering and default-class failures return errors without local recovery. Contract identity,
    /// arity, and satisfaction remain semantic checks. The current parameter span ends at its name
    /// or last bound; any default retains a separate span in its own payload.
    pub(super) fn parse_generic_params(&mut self) -> Result<Vec<TypeParam>, ParseError> {
        let mut added = Vec::new();
        let result = self.parse_generic_params_scoped(&mut added, false);
        for name in added {
            self.declared_type_names.remove(&name);
        }
        result
    }

    pub(super) fn parse_generic_params_scoped(
        &mut self,
        added: &mut Vec<String>,
        space_witnesses: bool,
    ) -> Result<Vec<TypeParam>, ParseError> {
        if !self.eat(&TokenKind::LtAscii) {
            return Ok(Vec::new());
        }

        let mut params = Vec::new();
        let mut seen_magnitudo = false;
        let mut seen_via = false;
        let mut seen_default = false;
        loop {
            let start = self.current_span();
            let space_kind = if space_witnesses
                && self.peek_raw_keyword_is(radix_lexer::KeywordId::Spatium)
            {
                self.advance();
                Some(SpaceParamKind::Space)
            } else if space_witnesses && self.peek_raw_keyword_is(radix_lexer::KeywordId::Punctum) {
                self.advance();
                Some(SpaceParamKind::Point)
            } else {
                None
            };
            if space_kind.is_some() && (seen_magnitudo || seen_via) {
                return Err(if seen_via {
                    self.generic_param_after_via_error()
                } else {
                    self.type_param_after_size_error()
                });
            }
            let (kind, name, numeric_marker) = if space_kind.is_some() {
                (GenericParamKind::Type, self.parse_ident()?, None)
            } else if self.starts_policy_generic_param() {
                self.advance();
                seen_via = true;
                (GenericParamKind::Policy, self.parse_ident()?, None)
            } else if self.eat_keyword_ident(TokenKind::Magnitudo) {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                seen_magnitudo = true;
                (GenericParamKind::Size, self.parse_ident()?, None)
            } else if let Some(marker_kind) = self.starts_numeric_type_param() {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                if seen_magnitudo {
                    return Err(self.type_param_after_size_error());
                }
                let marker = NumericParamMarker {
                    kind: marker_kind,
                    span: self.current_span(),
                };
                self.advance();
                (GenericParamKind::Type, self.parse_ident()?, Some(marker))
            } else {
                if seen_via {
                    return Err(self.generic_param_after_via_error());
                }
                if seen_magnitudo {
                    return Err(self.type_param_after_size_error());
                }
                (GenericParamKind::Type, self.parse_ident()?, None)
            };

            if kind == GenericParamKind::Type {
                let spelling = self.interner.resolve(name.name).to_owned();
                if self.declared_type_names.insert(spelling.clone()) {
                    added.push(spelling);
                }
            }

            // A type parameter may name contracts its witnesses must
            // declare. Inside `<…>` the comma separates parameters, so
            // several bounds join with `∩` only. Size parameters take no
            // bound; `implet` after one fails at the separator below.
            let mut bounds = Vec::new();
            if kind == GenericParamKind::Type
                && space_kind.is_none()
                && numeric_marker.is_none()
                && self.eat_keyword_ident(TokenKind::Implet)
            {
                loop {
                    bounds.push(self.parse_contract_ref()?);
                    if !self.eat(&TokenKind::Cap) {
                        break;
                    }
                }
            }

            // A `via` parameter may scope its policy words to an explicit
            // domain: a named enum (`via P ∈ MyEnum`) or an anonymous member
            // list (`via P ∈ [a, b]`). The domain precedes the optional
            // bare-member default, so `via P ∈ MyEnum = a` reads `<domain> = <default>`.
            let mut domain = None;
            let mut domain_end = name.span;
            if kind == GenericParamKind::Policy && self.eat(&TokenKind::ElementOf) {
                let parsed_domain = self.parse_type_param_domain()?;
                domain_end = match &parsed_domain {
                    TypeParamDomain::Named(ident) => ident.span,
                    TypeParamDomain::Members(members) => members
                        .last()
                        .map_or(self.previous_span(), |last| last.span),
                };
                domain = Some(parsed_domain);
            }

            if self.check_keyword_ident(TokenKind::Vel) {
                return Err(self.vel_generic_default_error());
            }

            let default = if space_kind.is_none() && self.eat(&TokenKind::Eq) {
                seen_default = true;
                Some(self.parse_generic_default(kind, &name)?)
            } else {
                if seen_default {
                    return Err(self.generic_default_not_trailing_error(&name));
                }
                None
            };
            let span = bounds
                .last()
                .map_or(start.merge(domain_end), |bound| start.merge(bound.span));
            params.push(TypeParam {
                kind,
                space_kind,
                name,
                numeric_marker,
                default,
                bounds,
                domain,
                span,
            });

            if !self.consume_item_separator(&TokenKind::GtAscii, "generic_parameters")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::GenericParametersEnd)?;
        Ok(params)
    }

    /// Parse one contract reference in an `implet` clause or bound.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// contract-ref := ident ('<' type (',' type)* '>')?
    /// ```
    ///
    /// No angle list yields empty `args`; an explicit list must contain a type. The source span
    /// extends through any arguments. This records syntax only: contract identity, required arity,
    /// and whether missing arguments are legal are semantic checks.
    pub(super) fn parse_contract_ref(&mut self) -> Result<ContractRefExpr, ParseError> {
        let name = self.parse_decl_name()?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::LtAscii) {
            loop {
                args.push(self.parse_type()?);
                if !self.consume_item_separator(&TokenKind::GtAscii, "type_parameters")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::ContractTypeArgumentsEnd)?;
        }
        let span = name.span.merge(self.previous_span());
        Ok(ContractRefExpr { name, args, span })
    }

    /// Parse the right side of `via P ∈ <domain>`.
    ///
    /// Written as a named enum or a bracketed member list:
    ///
    /// ```text
    /// domain := IDENTIFIER | '[' IDENTIFIER (',' IDENTIFIER)* ']'
    /// ```
    ///
    /// Braces are object/block syntax and are never a policy domain, so a
    /// `{` here is an expected-identifier error. A bracketed list must be
    /// non-empty and holds bare identifiers only; semantic analysis resolves
    /// the named enum's members and refuses unknown or duplicate members.
    pub(super) fn parse_type_param_domain(&mut self) -> Result<TypeParamDomain, ParseError> {
        if self.eat(&TokenKind::LBracket) {
            let mut members = Vec::new();
            loop {
                members.push(self.parse_ident()?);
                if !self.consume_item_separator(&TokenKind::RBracket, "policy_domain_members")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBracket, DiagnosticId::PolicyDomainMembersEnd)?;
            return Ok(TypeParamDomain::Members(members));
        }
        Ok(TypeParamDomain::Named(self.parse_ident()?))
    }

    /// Parse the `=` default of one generic parameter, by declared sort.
    ///
    /// Enter after `=`. A type default goes through `parse_type` (with a named rejection for an
    /// integer token); a size default consumes exactly one unsigned lexer integer and its span.
    /// Comma/`>` immediately after `=` gets the missing-value issue. Other wrong-class size
    /// payloads fail before consumption. `name` supplies the parameter identity in diagnostics.
    pub(super) fn parse_generic_default(
        &mut self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> Result<GenericParamDefault, ParseError> {
        let missing = matches!(self.peek().kind, TokenKind::Comma | TokenKind::GtAscii);
        if missing {
            return Err(self.generic_default_missing_value_error(kind, name));
        }
        match kind {
            GenericParamKind::Type => {
                if let TokenKind::Integer(_) = self.peek().kind {
                    return Err(self.generic_default_wrong_class_error(kind, name));
                }
                Ok(GenericParamDefault::Type(Box::new(self.parse_type()?)))
            }
            GenericParamKind::Size => {
                if let TokenKind::Integer(value) = self.peek().kind {
                    let span = self.current_span();
                    self.advance();
                    return Ok(GenericParamDefault::Size { value, span });
                }
                Err(self.generic_default_wrong_class_error(kind, name))
            }
            GenericParamKind::Policy => {
                if !matches!(self.peek().kind, TokenKind::Ident(_)) {
                    return Err(self.generic_default_wrong_class_error(kind, name));
                }
                let member = self.parse_ident()?;
                let span = member.span;
                Ok(GenericParamDefault::Policy(member, span))
            }
        }
    }

    /// Canonical sort key carried in wrong-class diagnostics, independent of reader locale.
    pub(super) fn generic_default_sort(kind: GenericParamKind) -> &'static str {
        match kind {
            GenericParamKind::Type => radix_lexer::KeywordId::Typus.canonical_key(),
            GenericParamKind::Size => radix_lexer::KeywordId::Magnitudo.canonical_key(),
            GenericParamKind::Policy => radix_lexer::KeywordId::Via.canonical_key(),
        }
    }

    /// Diagnostic payload-class key for a missing type or natural-literal default.
    pub(super) fn generic_default_expectation(kind: GenericParamKind) -> &'static str {
        match kind {
            GenericParamKind::Type => "type_annotation",
            GenericParamKind::Size => "natural_literal",
            GenericParamKind::Policy => "policy_member",
        }
    }

    /// Diagnose the removed runtime-coalescing default spelling at the current token.
    pub(super) fn vel_generic_default_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::RemovedCoalesceGenericDefault,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("keyword", "vel")
        .with_arg("replacement", "=")
    }

    /// Point at a parameter lacking a default after an earlier parameter supplied one.
    pub(super) fn generic_default_not_trailing_error(&self, name: &Ident) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultNotTrailing,
            ParseErrorKind::TypeParameterInvalid,
            name.span,
        )
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
    }

    /// Identify the parameter and required payload class at an empty `=` default position.
    pub(super) fn generic_default_missing_value_error(
        &self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultMissingValue,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
        .with_arg("expected", Self::generic_default_expectation(kind))
    }

    /// Identify both declared sort and parameter at a wrong-class default payload.
    pub(super) fn generic_default_wrong_class_error(
        &self,
        kind: GenericParamKind,
        name: &Ident,
    ) -> ParseError {
        ParseError::from_id(
            DiagnosticId::GenericDefaultWrongClass,
            ParseErrorKind::TypeParameterInvalid,
            self.current_span(),
        )
        .with_arg("sort", Self::generic_default_sort(kind))
        .with_arg("parameter", self.interner.resolve(name.name).to_owned())
        .with_arg("expected", Self::generic_default_expectation(kind))
    }

    /// The numeric-family marker the current word claims before a parameter name, if any.
    ///
    /// `fractus` is the active locale's float type spelling; `signatus` / `insignatus` / `bits`
    /// are contextual type-parameter keywords. Each is a marker only when an identifier follows,
    /// so a lone spelling remains an ordinary parameter name (`<float>`, `<signed>`).
    pub(super) fn starts_numeric_type_param(&self) -> Option<NumericParamKind> {
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return None;
        };
        if !matches!(self.peek_at(1).kind, TokenKind::Ident(_)) {
            return None;
        }
        match self.current_keyword_ident() {
            Some(TokenKind::Signatus) => return Some(NumericParamKind::Signed),
            Some(TokenKind::Insignatus) => return Some(NumericParamKind::Unsigned),
            Some(TokenKind::Bits) => return Some(NumericParamKind::Bits),
            Some(TokenKind::Verbum) => return Some(NumericParamKind::Word),
            Some(TokenKind::Pagina) => return Some(NumericParamKind::Page),
            _ => {}
        }
        let spelling = self.interner.resolve(symbol);
        let key = self
            .reader_type_latin_keys
            .get(spelling)
            .map(String::as_str)
            .or_else(|| {
                (self.keyword_surface != KeywordSurfaceMode::PackAuthoritative
                    || self.has_latin_fallback)
                    .then_some(spelling)
            })?;
        match radix_types::BuiltinTypeHead::from_canonical_name(key) {
            Some(radix_types::BuiltinTypeHead::Primitive(radix_types::Primitive::Float)) => {
                Some(NumericParamKind::Float)
            }
            Some(radix_types::BuiltinTypeHead::Decimal) => Some(NumericParamKind::Decimal),
            _ => None,
        }
    }
}
