//! Space and sum-type declaration parsing, extracted from `decl.rs`
//! (file-size split, 2026-12-27). Methods are on `Parser` alongside the
//! declarations that remain in `decl.rs`.

use super::*;

impl Parser {
    /// be a `spatium` member, used to break out when a closing `}` was omitted.
    pub(super) fn at_space_closing_recovery_boundary(&self) -> bool {
        if self.at_space_decl_head() {
            return true;
        }
        matches!(
            self.current_keyword_ident(),
            Some(
                TokenKind::Genus
                    | TokenKind::Implendum
                    | TokenKind::Typus
                    | TokenKind::Schema
                    | TokenKind::Ordo
                    | TokenKind::Discretio
                    | TokenKind::Importa
                    | TokenKind::Incipit
                    | TokenKind::Probandum
                    | TokenKind::Proba
            )
        )
    }

    /// Whether the cursor sits at a top-level declaration keyword that cannot
    /// continue a `spatium` expression across a newline.
    pub(crate) fn at_space_expr_decl_boundary(&self) -> bool {
        self.at_space_closing_recovery_boundary()
            || matches!(
                self.current_keyword_ident(),
                Some(TokenKind::Functio | TokenKind::Fixum | TokenKind::Varia | TokenKind::Sit)
            )
    }

    /// Whether a required space-expression operand is absent before a delimiter
    /// or the next top-level declaration on a new line.
    pub(super) fn at_space_expr_operand_missing(&self) -> bool {
        self.is_at_end()
            || self.check(&TokenKind::GtAscii)
            || self.check(&TokenKind::RParen)
            || self.check(&TokenKind::RBrace)
            || self.check(&TokenKind::At)
            || (self.raw_newline_before_next_word() && self.at_space_expr_decl_boundary())
    }

    /// Whether a required space-member expression (`domain`, `predicate`, or
    /// `∴` method body) is absent before the next boundary.
    pub(super) fn at_space_expr_missing(&self) -> bool {
        self.is_at_end()
            || self.check(&TokenKind::RBrace)
            || self.check(&TokenKind::At)
            || (self.raw_newline_before_next_word()
                && (self.at_space_member_head() || self.at_space_closing_recovery_boundary()))
    }

    /// Parse a named computational space declaration (`spatium Name<magnitudo Side> { ... }`
    /// or `spatium Name = space_expr`).
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// spatium-decl     := 'spatium' ident generic-params? ('{' space-member* '}' | '=' space-expr)
    /// space-member     := annotation* (space-axis | space-constraint | space-method)
    /// space-axis       := 'axis' ('magnitudo' | type) ident '∈' expr
    /// space-constraint := ('cum' | 'sine') expr
    /// space-method     := 'functio' ident '(' ')' '→' ('magnitudo' | type) '∴' expr
    /// ```
    pub(super) fn parse_space_decl(&mut self) -> Result<StmtKind, ParseError> {
        let mut added = Vec::new();
        let saved_value_bindings = self.null_type_value_bindings.clone();
        let result = self.parse_space_decl_scoped(&mut added);
        self.null_type_value_bindings = saved_value_bindings;
        for name in added {
            self.declared_type_names.remove(&name);
        }
        result
    }

    fn parse_space_decl_scoped(&mut self, added: &mut Vec<String>) -> Result<StmtKind, ParseError> {
        self.advance(); // consume `spatium` / `space`
        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params_scoped(added, true)?;
        let value_params = if self.eat(&TokenKind::LParen) {
            let params = self.parse_param_list()?;
            self.expect_issue(
                &TokenKind::RParen,
                DiagnosticId::FunctionDeclarationParametersEnd,
            )?;
            if params.is_empty() {
                return Err(ParseError::from_id(
                    DiagnosticId::ExpectedIdentifier,
                    ParseErrorKind::DeclarationInvalid,
                    self.previous_span(),
                ));
            }
            if let Some(param) = params.iter().find(|param| {
                param.sponte
                    || param.is_rest
                    || param.mode != AstParamMode::Owned
                    || param.ty.mode.is_some()
                    || param.alias.is_some()
                    || param.default.is_some()
                    || self.interner.resolve(param.name.name) == "?"
            }) {
                return Err(ParseError::from_id(
                    DiagnosticId::ExpectedIdentifier,
                    ParseErrorKind::DeclarationInvalid,
                    param.span,
                ));
            }
            params
        } else {
            Vec::new()
        };

        if self.eat(&TokenKind::Eq) {
            let derived = self.parse_space_expr()?;
            return Ok(StmtKind::Space(SpaceDecl {
                name,
                type_params,
                value_params,
                derived: Some(derived),
                axes: Vec::new(),
                constraints: Vec::new(),
                methods: Vec::new(),
                end_trivia: Vec::new(),
                opener_comment: None,
            }));
        }

        if !self.check(&TokenKind::LBrace) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBodyStart,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        self.advance();
        let opener_comment = self.parse_inline_comment();

        let mut axes = Vec::new();
        let mut constraints = Vec::new();
        let mut methods = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            if self.at_space_closing_recovery_boundary() {
                break;
            }
            let member_start_pos = self.pos;
            match self.parse_space_member() {
                Ok(SpaceMemberKind::Axis(axis)) => axes.push(axis),
                Ok(SpaceMemberKind::Constraint(constraint)) => constraints.push(constraint),
                Ok(SpaceMemberKind::Method(method)) => methods.push(method),
                Err(err) => {
                    self.errors.push(err);
                    if self.pos == member_start_pos && !self.is_at_end() {
                        self.advance_non_keyword();
                    }
                    self.synchronize_space_member();
                }
            }
        }

        if self.budget_exhausted {
            return Ok(StmtKind::Space(SpaceDecl {
                name,
                type_params,
                value_params,
                derived: None,
                axes,
                constraints,
                methods,
                end_trivia: Vec::new(),
                opener_comment,
            }));
        }

        let end_trivia = self.parse_block_end_trivia();
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SpaceBodyEnd)?;

        Ok(StmtKind::Space(SpaceDecl {
            name,
            type_params,
            value_params,
            derived: None,
            axes,
            constraints,
            methods,
            end_trivia,
            opener_comment,
        }))
    }

    /// Parse a computational space domain algebra expression (`space_expr`).
    ///
    /// Precedence (tightest to loosest):
    /// 1. Postfix specialization / refinement (`S<...>`, `S { ... }`)
    /// 2. Product (`×`)
    /// 3. Intersection (`∩`)
    /// 4. Union (`∪`) and Difference (`∖`), same precedence, left-associative
    /// 5. Function space (`→`), right-associative
    pub(crate) fn parse_space_expr(&mut self) -> Result<SpaceExpr, ParseError> {
        self.parse_space_expr_with_refinement(true)
    }

    fn parse_space_expr_without_trailing_refinement(&mut self) -> Result<SpaceExpr, ParseError> {
        self.parse_space_expr_with_refinement(false)
    }

    fn parse_space_expr_with_refinement(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::TypeInvalid, start, |parser| {
            parser.parse_space_mapping_expr(allow_refinement)
        })
    }

    fn parse_space_mapping_expr(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let domain = self.parse_space_union_expr(allow_refinement)?;
        if self.eat(&TokenKind::RelationArrow) {
            let right = self.parse_space_union_expr(allow_refinement)?;
            if self.check(&TokenKind::Arrow) || self.check(&TokenKind::RelationArrow) {
                return Err(ParseError::from_id(
                    DiagnosticId::SpaceRelationChain,
                    ParseErrorKind::Expected,
                    self.current_span(),
                ));
            }
            let span = domain.span.merge(right.span);
            return Ok(SpaceExpr {
                kind: SpaceExprKind::Relation {
                    left: Box::new(domain),
                    right: Box::new(right),
                },
                span,
            });
        }
        if !self.eat(&TokenKind::Arrow) {
            return Ok(domain);
        }
        let start = self.current_span();
        let codomain = self.nested(ParseErrorKind::TypeInvalid, start, |parser| {
            parser.parse_space_mapping_tail(allow_refinement)
        })?;
        let span = domain.span.merge(codomain.span);
        Ok(SpaceExpr {
            kind: SpaceExprKind::Mapping {
                domain: Box::new(domain),
                codomain: Box::new(codomain),
            },
            span,
        })
    }

    fn parse_space_mapping_tail(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let domain = self.parse_space_union_expr(allow_refinement)?;
        if self.check(&TokenKind::RelationArrow) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceRelationChain,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if !self.eat(&TokenKind::Arrow) {
            return Ok(domain);
        }
        let start = self.current_span();
        let codomain = self.nested(ParseErrorKind::TypeInvalid, start, |parser| {
            parser.parse_space_mapping_tail(allow_refinement)
        })?;
        let span = domain.span.merge(codomain.span);
        Ok(SpaceExpr {
            kind: SpaceExprKind::Mapping {
                domain: Box::new(domain),
                codomain: Box::new(codomain),
            },
            span,
        })
    }

    pub(super) fn parse_space_union_expr(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_inter_expr(allow_refinement)?;
        loop {
            let op = if self.eat(&TokenKind::Cup) {
                SpaceBinOp::Union
            } else if self.eat(&TokenKind::SetMinus) {
                SpaceBinOp::Difference
            } else {
                break;
            };
            self.charge_fold(start)?;
            let right = self.parse_space_inter_expr(allow_refinement)?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    pub(super) fn parse_space_inter_expr(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_product_expr(allow_refinement)?;
        while self.eat(&TokenKind::Cap) {
            self.charge_fold(start)?;
            let right = self.parse_space_product_expr(allow_refinement)?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op: SpaceBinOp::Intersection,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    pub(super) fn parse_space_product_expr(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_space_postfix_expr(allow_refinement)?;
        while self.eat(&TokenKind::Cross) {
            self.charge_fold(start)?;
            let right = self.parse_space_postfix_expr(allow_refinement)?;
            let span = expr.span.merge(right.span);
            expr = SpaceExpr {
                kind: SpaceExprKind::Binary {
                    left: Box::new(expr),
                    op: SpaceBinOp::Product,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(expr)
    }

    pub(super) fn parse_space_postfix_expr(
        &mut self,
        allow_refinement: bool,
    ) -> Result<SpaceExpr, ParseError> {
        let mut expr = self.parse_space_primary()?;
        loop {
            if self.check(&TokenKind::LtAscii) {
                let args = self.parse_space_type_arguments()?;
                let span = expr.span.merge(self.previous_span());
                expr = SpaceExpr {
                    kind: SpaceExprKind::Specialize {
                        base: Box::new(expr),
                        args,
                    },
                    span,
                };
            } else if !self.raw_newline_before_next_word() && self.eat(&TokenKind::LParen) {
                let mut args = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.is_at_end() {
                    args.push(self.parse_expression()?);
                    if !self.consume_item_separator(&TokenKind::RParen, "call_arguments")? {
                        break;
                    }
                }
                self.expect_issue(&TokenKind::RParen, DiagnosticId::CallArgumentsEnd)?;
                let span = expr.span.merge(self.previous_span());
                expr = SpaceExpr {
                    kind: SpaceExprKind::Apply {
                        base: Box::new(expr),
                        args: SpaceArguments(std::sync::Arc::new(args)),
                    },
                    span,
                };
            } else if allow_refinement
                && !self.raw_newline_before_next_word()
                && self.check(&TokenKind::LBrace)
            {
                let refinement = self.parse_space_refinement()?;
                let span = expr.span.merge(refinement.span);
                expr = SpaceExpr {
                    kind: SpaceExprKind::Refine {
                        base: Box::new(expr),
                        refinement,
                    },
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    pub(super) fn parse_space_primary(&mut self) -> Result<SpaceExpr, ParseError> {
        if self.at_space_expr_operand_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceExprExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if self.check(&TokenKind::Sigma) {
            return self.parse_space_binder_expr(SpaceBinderOp::Sum);
        }
        if self.check(&TokenKind::Pi) {
            return self.parse_space_binder_expr(SpaceBinderOp::Product);
        }
        let start = self.current_span();
        if self.eat(&TokenKind::LParen) {
            let inner = self.parse_space_expr()?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::SpaceExprParenthesisEnd)?;
            let span = start.merge(self.previous_span());
            return Ok(SpaceExpr {
                kind: SpaceExprKind::Paren(Box::new(inner)),
                span,
            });
        }
        if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceExprExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let mut path = vec![self.parse_ident()?];
        while self.eat(&TokenKind::Dot) {
            path.push(self.parse_ident()?);
        }
        let span = start.merge(self.previous_span());
        Ok(SpaceExpr {
            kind: SpaceExprKind::Named(path),
            span,
        })
    }

    /// Parse a dependent sum or product binder (`∑ t ∈ Team { Roster(t) }` or
    /// `∏ t ∈ Team { Roster(t) }`).
    ///
    /// WHY: unparenthesized trailing `space_refinement` is suppressed inside the
    /// domain slot so `∑ t ∈ Team { Roster(t) }` always reads `{ Roster(t) }` as
    /// the binder body; parenthesized refinements `∑ t ∈ (Team { with ... }) { ... }`
    /// re-enable refinement inside `(...)`.
    fn parse_space_binder_expr(&mut self, op: SpaceBinderOp) -> Result<SpaceExpr, ParseError> {
        let start = self.current_span();
        self.advance(); // consume `∑` or `∏`
        if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderArity,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let binder = self.parse_ident()?;
        if self.check(&TokenKind::Comma)
            || matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
        {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderArity,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if !self.eat(&TokenKind::ElementOf) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderDomainExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if self.check(&TokenKind::LBrace) || self.at_space_expr_operand_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderDomainExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let domain = self.parse_space_expr_without_trailing_refinement()?;
        if !self.eat(&TokenKind::LBrace) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderBodyDelimiter,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("delimiter", "{"));
        }
        let body = self.parse_space_expr()?;
        if !self.eat(&TokenKind::RBrace) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceBinderBodyDelimiter,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("delimiter", "}"));
        }
        let span = start.merge(self.previous_span());
        Ok(SpaceExpr {
            kind: SpaceExprKind::Binder {
                op,
                binder,
                domain: Box::new(domain),
                body: Box::new(body),
            },
            span,
        })
    }

    pub(crate) fn parse_space_type_arguments(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        self.advance(); // consume `<`
        if self.check(&TokenKind::GtAscii) {
            return Err(ParseError::from_id(
                DiagnosticId::ExpectedTypeName,
                ParseErrorKind::TypeInvalid,
                self.current_span(),
            ));
        }
        let mut args = Vec::new();
        loop {
            args.push(self.parse_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        Ok(args)
    }

    pub(super) fn parse_space_refinement(&mut self) -> Result<SpaceRefinement, ParseError> {
        let start = self.current_span();
        self.advance(); // consume `{`
        let opener_comment = self.parse_inline_comment();
        let mut constraints = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() && !self.budget_exhausted {
            if self.check(&TokenKind::GtAscii)
                || (self.raw_newline_before_next_word() && self.at_space_expr_decl_boundary())
            {
                break;
            }
            let leading_trivia = self.parse_leading_trivia();
            let item_start = self.current_span();
            let annotations = self.parse_annotations()?;
            if self.is_keyword_key(radix_lexer::KeywordId::Cum) {
                constraints.push(self.parse_space_constraint(
                    SpaceConstraintPolarity::With,
                    leading_trivia,
                    annotations,
                    item_start,
                )?);
            } else if self.is_keyword_key(radix_lexer::KeywordId::Sine) {
                constraints.push(self.parse_space_constraint(
                    SpaceConstraintPolarity::Without,
                    leading_trivia,
                    annotations,
                    item_start,
                )?);
            } else {
                return Err(ParseError::from_id(
                    DiagnosticId::SpaceRefinementConstraintExpected,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
        }

        let end_trivia = self.parse_block_end_trivia();
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SpaceRefinementEnd)?;
        let span = start.merge(self.previous_span());
        if constraints.is_empty() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceRefinementEmpty,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        Ok(SpaceRefinement::new(
            constraints,
            opener_comment,
            end_trivia,
            span,
        ))
    }

    /// Synchronize inside a `spatium` body after a malformed member.
    pub(super) fn synchronize_space_member(&mut self) {
        let mut brace_depth: u32 = 0;
        while !self.is_at_end() {
            if brace_depth == 0
                && (self.check(&TokenKind::RBrace)
                    || self.at_space_member_head()
                    || self.at_space_closing_recovery_boundary())
            {
                return;
            }
            match self.peek().kind {
                TokenKind::LBrace => {
                    brace_depth = brace_depth.saturating_add(1);
                    self.advance_non_keyword();
                }
                TokenKind::RBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    self.advance_non_keyword();
                }
                _ => {
                    self.advance_non_keyword();
                }
            }
        }
    }

    /// Parse one annotated `spatium` member (`axis`, `cum`/`sine`, or `functio`).
    pub(super) fn parse_space_member(&mut self) -> Result<SpaceMemberKind, ParseError> {
        let leading_trivia = self.parse_leading_trivia();
        let start = self.current_span();
        let annotations = self.parse_annotations()?;

        if self.check_keyword_ident(TokenKind::Axis) {
            self.parse_space_axis(leading_trivia, annotations, start)
                .map(SpaceMemberKind::Axis)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Cum) {
            self.parse_space_constraint(
                SpaceConstraintPolarity::With,
                leading_trivia,
                annotations,
                start,
            )
            .map(SpaceMemberKind::Constraint)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Sine) {
            self.parse_space_constraint(
                SpaceConstraintPolarity::Without,
                leading_trivia,
                annotations,
                start,
            )
            .map(SpaceMemberKind::Constraint)
        } else if self.check_keyword_ident(TokenKind::Functio) {
            self.parse_space_method(leading_trivia, annotations, start)
                .map(SpaceMemberKind::Method)
        } else {
            Err(ParseError::from_id(
                DiagnosticId::SpaceUnexpectedMember,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ))
        }
    }

    /// Parse `axis ('magnitudo' | type) IDENTIFIER '∈' expr`.
    pub(super) fn parse_space_axis(
        &mut self,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceAxis, ParseError> {
        self.expect_keyword_ident(TokenKind::Axis)?;
        let ty = self.parse_space_type()?;
        let name = self.parse_param_name()?;
        if !self.eat(&TokenKind::ElementOf) {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceAxisMembershipExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceAxisMissingDomain,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let domain = Box::new(self.parse_space_axis_domain()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceAxis {
            leading_trivia,
            trailing_comment,
            annotations,
            ty,
            name,
            domain,
            span,
        })
    }

    /// Parse `('cum' | 'sine') expr`.
    pub(super) fn parse_space_constraint(
        &mut self,
        polarity: SpaceConstraintPolarity,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceConstraint, ParseError> {
        let keyword_span = self.advance().span;
        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceConstraintMissingPredicate,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let predicate = Box::new(self.parse_space_member_expr()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceConstraint {
            leading_trivia,
            trailing_comment,
            annotations,
            polarity,
            keyword_span,
            predicate,
            span,
        })
    }

    /// Parse `functio IDENTIFIER '(' ')' '→' ('magnitudo' | type) '∴' expr`.
    pub(super) fn parse_space_method(
        &mut self,
        leading_trivia: Vec<Trivia>,
        annotations: Vec<Annotation>,
        start: Span,
    ) -> Result<SpaceMethod, ParseError> {
        self.expect_keyword_ident(TokenKind::Functio)?;
        let name = self.parse_member_ident()?;

        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params_start = self.current_span();
        let params = self.parse_param_list()?;
        let params_end = self.previous_span();
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;
        if !params.is_empty() {
            self.errors.push(ParseError::from_id(
                DiagnosticId::SpaceMethodParamsNotAllowed,
                ParseErrorKind::DeclarationInvalid,
                params_start.merge(params_end),
            ));
        }

        if !self.eat(&TokenKind::Arrow) {
            let err_span = self.current_span();
            if self.check(&TokenKind::LBrace) {
                let _ = self.parse_block();
            }
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodReturnTypeRequired,
                ParseErrorKind::DeclarationInvalid,
                err_span,
            ));
        }

        let ret = self.parse_space_type()?;

        if !self.eat(&TokenKind::Therefore) {
            let err_span = self.current_span();
            if self.check(&TokenKind::LBrace) {
                let _ = self.parse_block();
            }
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodThereforeBodyRequired,
                ParseErrorKind::DeclarationInvalid,
                err_span,
            ));
        }

        if self.at_space_expr_missing() {
            return Err(ParseError::from_id(
                DiagnosticId::SpaceMethodThereforeBodyRequired,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }

        let body = Box::new(self.parse_space_member_expr()?);
        let span = start.merge(self.previous_span());
        let trailing_comment = self.parse_inline_comment();
        Ok(SpaceMethod {
            leading_trivia,
            trailing_comment,
            annotations,
            name,
            ret,
            body,
            span,
        })
    }

    // ENUM AND UNION DECLARATIONS

    /// Parse a data-only enum with optional literal discriminants.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// enum-decl := `ordo` ident '{' (enum-member (',' enum-member)*)? '}'
    /// enum-member := ident ('=' (signed-integer | string))?
    /// ```
    ///
    /// Missing values remain `None`, not parser-assigned ordinals. Integers must fit `i64`,
    /// including its minimum negative value; only `String` tokens are accepted as string values.
    /// Members require commas with no trailing comma. A misplaced function is consumed and
    /// diagnosed separately, while other member syntax errors propagate out of the declaration.
    pub(super) fn parse_enum_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Ordo)?;
        let name = self.parse_decl_name()?;
        self.reject_sum_type_implements()?;

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::EnumBodyStart)?;

        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            if self.skip_sum_type_function(None)? {
                continue;
            }
            let start = self.current_span();
            let annotations = if self.check(&TokenKind::At) {
                self.parse_annotations()?
            } else {
                Vec::new()
            };
            let member_name = self.parse_ident()?;

            let value = if self.eat(&TokenKind::Eq) {
                match self.peek().kind {
                    TokenKind::Integer(n) => {
                        self.advance();
                        // Enum payloads keep a checked signed contract: the u64
                        // magnitude must fit the i64 domain explicitly.
                        match i64::try_from(n) {
                            Ok(n) => Some(EnumValue::Integer(n)),
                            Err(_) => {
                                return Err(ParseError::from_id(
                                    DiagnosticId::EnumValueOutOfRange,
                                    ParseErrorKind::Unexpected,
                                    self.previous_span(),
                                ));
                            }
                        }
                    }
                    TokenKind::Minus => {
                        self.advance();
                        if let TokenKind::Integer(n) = self.peek().kind {
                            self.advance();
                            // The i64::MIN magnitude (2^63) is the only value
                            // whose negation cannot round-trip through i64.
                            let negated = if n == (i64::MAX as u64) + 1 {
                                Some(i64::MIN)
                            } else {
                                i64::try_from(n).ok().map(|n| -n)
                            };
                            match negated {
                                Some(n) => Some(EnumValue::Integer(n)),
                                None => {
                                    return Err(ParseError::from_id(
                                        DiagnosticId::EnumValueOutOfRange,
                                        ParseErrorKind::Unexpected,
                                        self.previous_span(),
                                    ));
                                }
                            }
                        } else {
                            return Err(ParseError::from_id(
                                DiagnosticId::EnumMemberValueNumber,
                                ParseErrorKind::Expected,
                                self.current_span(),
                            )
                            .with_arg("expected", "number"));
                        }
                    }
                    TokenKind::String(s) => {
                        self.advance();
                        Some(EnumValue::String(s))
                    }
                    _ => {
                        return Err(ParseError::from_id(
                            DiagnosticId::EnumMemberValue,
                            ParseErrorKind::Expected,
                            self.current_span(),
                        )
                        .with_arg("expected", "value"));
                    }
                }
            } else {
                None
            };

            let span = start.merge(self.previous_span());
            members.push(EnumMember {
                leading_trivia,
                annotations,
                name: member_name,
                value,
                span,
            });

            // A misplaced `functio` member reports its data-only diagnostic
            // rather than a missing separator before it.
            if !self.check_keyword_ident(TokenKind::Functio)
                && !self.consume_item_separator(&TokenKind::RBrace, "enum_members")?
            {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::EnumBodyEnd)?;

        Ok(StmtKind::Enum(EnumDecl { name, members }))
    }

    /// Parse a tagged union's shared-field prefix followed by its variants.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// union-decl := `discretio` ident generic-params? '{' shared-prefix? variant-list '}'
    /// shared-prefix := annotation+ field-decl (annotation* field-decl)*
    /// variant-list := variant (',' variant)*
    /// variant := ident ('{' field* '}')?
    /// field := type ident
    /// ```
    ///
    /// An annotation starts the shared-field region. Once that region has begun, an unannotated
    /// member is tried as a field; failed speculation restores cursor, node IDs, and diagnostics
    /// before trying a variant. Once any variant is read, the shared-field region never reopens.
    /// Variants use commas, but their payload fields form declaration blocks and reject commas.
    /// An empty payload vector means no payload fields; an empty shared-field list is retained.
    /// The grammar requires at least one variant, so a body with none is refused by name rather
    /// than retained as a variant-less union: `numquam` names the uninhabited type.
    /// Fields marked `@ commune` cannot be redeclared in a variant. Misplaced functions are
    /// consumed and diagnosed, not retained as union members; other failures propagate.
    pub(super) fn parse_union_decl(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Discretio)?;
        let name = self.parse_decl_name()?;
        let type_params = self.parse_generic_params()?;
        self.reject_sum_type_implements()?;

        let body_start = self
            .expect_issue(&TokenKind::LBrace, DiagnosticId::UnionBodyStart)?
            .span;

        let mut shared_fields = Vec::new();
        let mut variants = Vec::new();
        let mut declaration_region_started = false;
        let mut parsing_variants = false;
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let leading_trivia = self.parse_leading_trivia();
            if self.skip_sum_type_function(None)? {
                continue;
            }

            let mut variant_annotations = Vec::new();
            if !parsing_variants {
                let start = self.current_span();
                if self.check(&TokenKind::At) {
                    let annotations = self.parse_annotations()?;
                    if self.skip_sum_type_function(Some(start))? {
                        continue;
                    }
                    let has_shared = annotations.iter().any(|annotation| {
                        matches!(
                            &annotation.kind,
                            AnnotationKind::Statement(stmt)
                                if stmt.family == Some(AnnotationFamily::Shared)
                        )
                    });
                    if has_shared || declaration_region_started {
                        let after_annots = self.checkpoint();
                        if let Ok(field) = self.parse_field_decl(false) {
                            declaration_region_started = true;
                            self.check_kernel_tier_target(&annotations);
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        if has_shared {
                            self.restore(after_annots);
                            self.check_kernel_tier_target(&annotations);
                            let field = self.parse_field_decl(false)?;
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        self.restore(after_annots);
                        variant_annotations = annotations;
                    } else {
                        let after_annots = self.checkpoint();
                        if let Ok(field) = self.parse_field_decl(false) {
                            declaration_region_started = true;
                            self.check_kernel_tier_target(&annotations);
                            shared_fields.push(UnionField {
                                leading_trivia,
                                annotations,
                                field,
                                span: start.merge(self.previous_span()),
                            });
                            continue;
                        }
                        self.restore(after_annots);
                        variant_annotations = annotations;
                    }
                } else if declaration_region_started {
                    let checkpoint = self.checkpoint();
                    if let Ok(field) = self.parse_field_decl(false) {
                        shared_fields.push(UnionField {
                            leading_trivia,
                            annotations: Vec::new(),
                            field,
                            span: start.merge(self.previous_span()),
                        });
                        continue;
                    }
                    self.restore(checkpoint);
                }
            } else if self.check(&TokenKind::At) {
                variant_annotations = self.parse_annotations()?;
            }

            parsing_variants = true;
            let start = self.current_span();
            let variant_name = self.parse_ident()?;

            let fields = if self.eat(&TokenKind::LBrace) {
                let mut fields = Vec::new();
                while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
                    let field_start = self.current_span();
                    let ty = self.parse_type()?;
                    let field_name = self.parse_ident()?;
                    if self.variant_redeclares_shared_field(field_name.name, &shared_fields) {
                        return Err(ParseError::from_id(
                            DiagnosticId::ParseUnionVariantRedeclaresSharedField,
                            ParseErrorKind::Expected,
                            field_name.span,
                        ));
                    }
                    let field_span = field_start.merge(self.previous_span());
                    fields.push(VariantField {
                        ty,
                        name: field_name,
                        span: field_span,
                    });
                    self.reject_declaration_block_comma("discretio_payload")?;
                }
                self.expect_issue(&TokenKind::RBrace, DiagnosticId::UnionVariantFieldsEnd)?;
                fields
            } else {
                Vec::new()
            };

            let span = start.merge(self.previous_span());
            variants.push(Variant {
                leading_trivia,
                annotations: variant_annotations,
                name: variant_name,
                fields,
                span,
            });

            // A misplaced `functio` member reports its data-only diagnostic
            // rather than a missing separator before it.
            if !self.check_keyword_ident(TokenKind::Functio)
                && !self.consume_item_separator(&TokenKind::RBrace, "discretio_variants")?
            {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::UnionBodyEnd)?;

        // WHY: the grammar requires at least one variant, and `numquam` is the
        // canonical uninhabited type. A variant-less union would be a second,
        // accidental one that zero-initialization cannot construct.
        if variants.is_empty() {
            return Err(ParseError::from_id(
                DiagnosticId::UnionRequiresVariant,
                ParseErrorKind::DeclarationInvalid,
                body_start.merge(self.previous_span()),
            ));
        }

        Ok(StmtKind::Union(UnionDecl {
            name,
            type_params,
            shared_fields,
            variants,
        }))
    }
}
