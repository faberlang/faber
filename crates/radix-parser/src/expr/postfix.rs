use super::*;

impl Parser {
    /// Parse postfix operations at the tightest tier, with conversions when enabled.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   postfix := primary suffix*
    ///   suffix := call | member | index | transpose | imaginary | gradient | cast
    ///           | optional-chain | non-null-chain | conversion
    ///   call := [type-args] `(` args `)`
    ///   member := `.` ident
    ///   index := `[` expr `]`
    ///   superscript-power := `⁻? [⁰¹²³⁴⁵⁶⁷⁸⁹]+`
    ///   transpose := `⊺`
    ///   imaginary := `ⅈ`
    ///   gradient := '∇' ['[' expression (',' expression)* ']']
    ///   cast := `∷` type
    ///   optional-chain := '?' ident | '?[' expr `]` | '?(' args `)`
    ///   non-null-chain := '!' ident | '![' expr `]` | '!(' args `)`
    ///   conversion := '↦' target ['via' ident] ['⊥' default]
    /// ```
    ///
    /// Keeping every postfix form in one loop preserves left-to-right chaining
    /// (`a.b(c)[d]`) and prevents casts/conversions from accidentally binding at
    /// a different level than calls or optional chaining. The gradient suffix
    /// consumes its optional selector bracket here, before the loop resumes, so
    /// later postfix operations apply to the gradient result — never to the
    /// selector list. A tentative `<...>` commits as call arguments only when
    /// `(` follows; otherwise the cursor is restored for comparison parsing.
    /// Each possible suffix charges the fold budget before dispatch, even a
    /// failed generic-call probe. A call default is handled after the loop,
    /// only when the chain's final node is an ordinary `Call`.
    pub(super) fn parse_postfix_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_primary()?;

        loop {
            if self.budget_exhausted {
                return Err(self.spent_budget_error(ParseErrorKind::ExpressionInvalid, start));
            }
            let has_conversion_postfix =
                self.conversion_postfix_enabled && self.at_conversion_postfix();
            let at_retired_qdot = self.at_retired_dotted_member(&TokenKind::Question);
            let at_opt_member = self.at_optional_member();
            let at_retired_bdot = self.at_retired_dotted_member(&TokenKind::Bang);
            let at_non_null_member = self.at_non_null_member();
            let at_member_dot = self.check(&TokenKind::Dot) && !self.at_ascii_range_dots();
            let has_postfix = self.check(&TokenKind::LtAscii)
                || self.check(&TokenKind::LParen)
                || at_member_dot
                || self.check(&TokenKind::LBracket)
                || matches!(self.peek().kind, TokenKind::SuperscriptInt { .. })
                || self.check(&TokenKind::Transpose)
                || self.check(&TokenKind::Imaginary)
                || matches!(
                    self.peek().kind,
                    TokenKind::RetiredGlyph {
                        canonical: radix_lexer::CanonicalGlyphToken::Transpose,
                        ..
                    }
                )
                || self.check(&TokenKind::Nabla)
                || at_retired_qdot
                || at_opt_member
                || self.check(&TokenKind::QuestionBracket)
                || self.check(&TokenKind::QuestionParen)
                || at_retired_bdot
                || at_non_null_member
                || self.check(&TokenKind::BangBracket)
                || self.check(&TokenKind::BangParen)
                || (self.check(&TokenKind::Bang) && !self.bang_eq_ascii_pair())
                || self.check_keyword(&TokenKind::Verte)
                || has_conversion_postfix;
            if has_postfix {
                self.charge_fold(start)?;
            }
            if self.check(&TokenKind::LtAscii) {
                let checkpoint = self.checkpoint();
                if let Ok(type_args) = self.parse_call_type_args()
                    && self.check(&TokenKind::LParen)
                {
                    self.warn_unindented_postfix();
                    expr = self.parse_call_postfix(start, expr, type_args)?;
                    continue;
                }
                self.restore(checkpoint);
                break;
            } else if self.check(&TokenKind::LParen) {
                self.warn_unindented_postfix();
                expr = self.parse_call_postfix(start, expr, Vec::new())?;
            } else if at_member_dot {
                expr = self.parse_member_postfix(start, expr)?;
            } else if self.check(&TokenKind::LBracket) {
                self.warn_unindented_postfix();
                expr = self.parse_index_postfix(start, expr)?;
            } else if let TokenKind::SuperscriptInt { negative, value } = self.peek().kind {
                expr = self.parse_superscript_power_postfix(start, expr, negative, value);
            } else if let TokenKind::RetiredGlyph {
                canonical: radix_lexer::CanonicalGlyphToken::Transpose,
                id,
            } = self.peek().kind
            {
                if !self.record_retired_glyph(radix_lexer::CanonicalGlyphToken::Transpose, id) {
                    break;
                }
                expr = self.parse_transpose_postfix(start, expr);
            } else if self.check(&TokenKind::Transpose) {
                expr = self.parse_transpose_postfix(start, expr);
            } else if self.check(&TokenKind::Imaginary) {
                expr = self.parse_imaginary_postfix(start, expr);
            } else if self.check(&TokenKind::Nabla) {
                expr = self.parse_gradient_postfix(start, expr)?;
            } else if at_retired_qdot {
                expr = self.parse_retired_dotted_member(start, expr, PostfixFamily::Optional)?;
            } else if at_opt_member {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Member,
                )?;
            } else if self.check(&TokenKind::QuestionBracket) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Index,
                )?;
            } else if self.check(&TokenKind::QuestionParen) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Call,
                )?;
            } else if at_retired_bdot {
                expr = self.parse_retired_dotted_member(start, expr, PostfixFamily::NonNull)?;
            } else if at_non_null_member {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Member,
                )?;
            } else if self.check(&TokenKind::BangBracket) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Index,
                )?;
            } else if self.check(&TokenKind::BangParen) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Call,
                )?;
            } else if self.check(&TokenKind::Bang) && !self.bang_eq_ascii_pair() {
                let bang_span = self.current_span();
                self.advance();
                self.errors.push(ParseError::from_id(
                    DiagnosticId::PostfixBangUnwrapRejected,
                    ParseErrorKind::ExpressionInvalid,
                    bang_span,
                ));
            } else if self.check_keyword(&TokenKind::Verte) {
                expr = self.parse_ascription_postfix(start, expr)?;
            } else if has_conversion_postfix {
                expr = self.parse_conversion_postfix(expr, start)?;
            } else {
                break;
            }
        }

        if matches!(expr.kind, ExprKind::Call(_) | ExprKind::Route(_))
            && self.check(&TokenKind::UpTack)
        {
            return self.parse_call_default(start, expr);
        }
        Ok(expr)
    }

    pub(crate) fn warn_unindented_postfix(&mut self) {
        let Some(statement) = self.statement_start else {
            return;
        };
        let span = self.current_span();
        let Some(before) = self.source.get(..span.start as usize) else {
            return;
        };
        let Some(stmt_before) = self.source.get(..statement.start as usize) else {
            return;
        };
        // A postfix crosses a physical line relative to the preceding token, not
        // merely relative to the statement (which may itself be multiline).
        let previous = self.previous_span();
        let Some(gap) = self.source.get(previous.end as usize..span.start as usize) else {
            return;
        };
        if !gap.contains('\n') {
            return;
        }
        let column = before.rsplit('\n').next().unwrap_or("").chars().count();
        let statement_column = stmt_before
            .rsplit('\n')
            .next()
            .unwrap_or("")
            .chars()
            .count();
        if column <= statement_column {
            let delimiter = if self.check(&TokenKind::LParen) {
                "("
            } else {
                "["
            };
            self.syntax_deprecations.push(
                ParseError::from_id(
                    DiagnosticId::UnindentedPostfixContinuation,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                )
                .with_arg("delimiter", delimiter),
            );
        }
    }

    /// Parse the `⊥ default` that follows a chain whose final node is a call.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   callDefault := call '⊥' unary
    /// ```
    ///
    /// WHY: the default binds at the postfix tier, like the conversion
    /// default, so `f() ⊥ 0 + 1` is `(f() ⊥ 0) + 1`. Only a call operand is
    /// admitted here; whether the call is failable is a semantic question.
    pub(super) fn parse_call_default(
        &mut self,
        start: Span,
        call: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let default = Box::new(self.parse_unary_inner()?);
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultWithPropagation));
        }
        Ok(self.postfix_expr(
            start,
            ExprKind::CallDefault(CallDefaultExpr {
                call: Box::new(call),
                default,
            }),
        ))
    }

    /// Allocate a postfix wrapper spanning `start` through the last consumed token.
    ///
    /// The caller has already consumed and validated its suffix, including any
    /// closing delimiter; this helper neither parses nor charges a fold.
    pub(super) fn postfix_expr(&mut self, start: Span, kind: ExprKind) -> Expr {
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Expr { id, kind, span }
    }

    /// Finish a call with the cursor on `(` and already-parsed type arguments.
    ///
    /// An empty `type_args` means no explicit list was supplied. Only a direct
    /// string or forma literal callee permits argument labels; parentheses or
    /// other expression wrappers do not qualify. Consumes both parentheses and
    /// propagates argument or missing-close errors without rolling back.
    pub(super) fn parse_call_postfix(
        &mut self,
        start: Span,
        callee: Expr,
        type_args: Vec<GenericArgExpr>,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let allows_template_labels = matches!(
            &callee.kind,
            ExprKind::Literal(Literal::String(_) | Literal::Template(_))
        );
        let args = self.parse_argument_list(allows_template_labels)?;
        self.expect_issue(&TokenKind::RParen, DiagnosticId::CallArgumentsEnd)?;
        // A policy modifier on a call belongs inside `<...>` (`call<via sum>(...)`),
        // never as a trailing `via <ident>` clause. Preserve trailing `via` when this
        // call sits directly at the top level of a conversion RHS (`↤` / `↦`).
        if self.conversion_rhs_allows_via_at != Some(self.expression_contexts)
            && !self.raw_newline_before_next_word()
            && self.check_keyword_ident(TokenKind::Via)
        {
            let checkpoint = self.checkpoint();
            let via_span = self.current_span();
            self.advance();
            if !self.raw_newline_before_next_word()
                && matches!(self.peek().kind, TokenKind::Ident(_))
            {
                return Err(ParseError::from_id(
                    DiagnosticId::CallTrailingViaPolicy,
                    ParseErrorKind::ExpressionInvalid,
                    via_span,
                ));
            }
            self.restore(checkpoint);
        }
        Ok(self.postfix_expr(
            start,
            ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args,
                args,
            }),
        ))
    }

    /// Consume `.` and one contextual member identifier, preserving the receiver chain.
    pub(super) fn parse_member_postfix(
        &mut self,
        start: Span,
        object: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let member = self.parse_member_ident()?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member,
            }),
        ))
    }

    /// Consume `[` and one full index expression, requiring the matching `]`.
    ///
    /// A comma after that expression is rejected with the coordinate-index hint;
    /// rank and index-type validity are not known until semantic analysis.
    pub(super) fn parse_index_postfix(
        &mut self,
        start: Span,
        object: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let index = Box::new(self.parse_expression()?);
        // `m[r, c]` is a coordinate read spelled as one bracketed list,
        // `m[[r, c]]`. The comma after the first index is the did-you-mean
        // hinge; the receiver's rank is unknown at parse time, so the hint
        // applies to every rank-N coordinate index.
        if self.check(&TokenKind::Comma) {
            return Err(ParseError::from_id(
                DiagnosticId::IndexCoordinateComma,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::IndexEnd)?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Index(IndexExpr {
                object: Box::new(object),
                index,
            }),
        ))
    }

    /// Record the migration diagnostic while preserving the transpose marker for recovery.
    /// Consume `⊺` and wrap `object` in a zero-argument call of the marker method.
    ///
    /// The marker member span is the glyph; member and call spans cover the
    /// complete receiver chain. Typechecking, not parsing, enforces the glyph's
    /// operand/rank restrictions before selecting the transpose intrinsic.
    pub(super) fn parse_transpose_postfix(&mut self, start: Span, object: Expr) -> Expr {
        let glyph_span = self.current_span();
        self.advance();
        // The private marker and canonical intrinsic spellings are already in
        // the source interner (interned once at parser construction) so
        // semantic checking can rewrite the HIR method name without inventing
        // a second string table.
        let method = Ident {
            name: self.transpose_marker_glyph_method,
            span: glyph_span,
        };
        let callee = Expr {
            id: self.next_id(),
            kind: ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member: method,
            }),
            span: start.merge(glyph_span),
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args: Vec::new(),
            }),
            span: start.merge(glyph_span),
        }
    }

    /// Consume `ⅈ` and wrap `object` in a zero-argument call of the imaginary marker method.
    ///
    /// GRAMMAR: `imaginary_suffix := 'ⅈ'` in `call_expr`.
    /// The marker member span is the glyph; member and call spans cover the complete
    /// receiver chain. Typechecking, not parsing, enforces signed binary float or
    /// complex operand restrictions.
    pub(super) fn parse_imaginary_postfix(&mut self, start: Span, object: Expr) -> Expr {
        let glyph_span = self.current_span();
        self.advance();
        let method = Ident {
            name: self.imaginary_marker_glyph_method,
            span: glyph_span,
        };
        let callee = Expr {
            id: self.next_id(),
            kind: ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member: method,
            }),
            span: start.merge(glyph_span),
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args: Vec::new(),
            }),
            span: start.merge(glyph_span),
        }
    }

    /// Consume a superscript integer token and wrap `object` in a single-argument
    /// call of the power marker method (`object.power(n)` / `object.power(-n)`).
    ///
    /// GRAMMAR: `superscript_power_suffix := SUPERSCRIPT_INT` in `call_expr`.
    /// The receiver is stored once as the method-call object (no duplicate evaluation).
    /// Receiver-specific exponent validation stays in semantic typechecking.
    pub(super) fn parse_superscript_power_postfix(
        &mut self,
        start: Span,
        object: Expr,
        negative: bool,
        value: u64,
    ) -> Expr {
        let sup_span = self.current_span();
        self.advance();
        let method = Ident {
            name: self.power_marker_glyph_method,
            span: sup_span,
        };
        let callee = Expr {
            id: self.next_id(),
            kind: ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member: method,
            }),
            span: start.merge(sup_span),
        };
        let magnitude = Expr {
            id: self.next_id(),
            kind: ExprKind::Literal(Literal::Int(value)),
            span: sup_span,
        };
        let exp_expr = if negative {
            Expr {
                id: self.next_id(),
                kind: ExprKind::Unary(UnaryExpr {
                    op: UnOp::Neg,
                    operand: Box::new(magnitude),
                }),
                span: sup_span,
            }
        } else {
            magnitude
        };
        let arg = Argument {
            label: None,
            is_spread: false,
            marker: None,
            axis: false,
            value: Box::new(exp_expr),
            span: sup_span,
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args: vec![arg],
            }),
            span: start.merge(sup_span),
        }
    }

    /// Parse the postfix gradient suffix `∇ [places]?` bound to an already-parsed
    /// forward expression.
    ///
    /// The gradient glyph is a structural postfix operator, never a prefix unary
    /// form. The optional selector bracket is consumed here, before the ordinary
    /// postfix loop resumes, so later postfix operations apply to the gradient
    /// result. Trivia is ignored, so `loss(x) ∇[x]` and `loss(x) ∇ [x]` have
    /// the same syntax shape. An empty selector vector means no bracket was
    /// authored; explicit `∇ []` is an error. Selector expressions are kept in
    /// source order, and semantic analysis determines whether they are places.
    pub(super) fn parse_gradient_postfix(
        &mut self,
        start: Span,
        call: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let selectors = if self.check(&TokenKind::LBracket) {
            self.advance();
            if self.check(&TokenKind::RBracket) {
                return Err(self.expected_expression_error(DiagnosticId::GradientEmptySelectorList));
            }
            let mut selectors = Vec::new();
            loop {
                selectors.push(self.parse_expression()?);
                if !self.consume_item_separator(&TokenKind::RBracket, "gradient_selectors")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBracket, DiagnosticId::GradientSelectorsEnd)?;
            selectors
        } else {
            Vec::new()
        };
        Ok(self.postfix_expr(
            start,
            ExprKind::Gradient(GradientExpr {
                call: Box::new(call),
                selectors,
            }),
        ))
    }

    /// Whether the token at `offset` can occupy a member-identifier slot.
    pub(super) fn peek_is_member_ident_at(&self, offset: usize) -> bool {
        let kind = &self.peek_at(offset).kind;
        matches!(kind, TokenKind::Ident(_))
            || radix_lexer::keyword_allowed_as_ident(KeywordOwner::MemberIdentifier, kind).is_some()
    }

    /// Whether the cursor sits on a retired dotted member opener (`?.` or `!.`).
    pub(super) fn at_retired_dotted_member(&self, kind: &TokenKind) -> bool {
        self.check(kind)
            && !self.raw_newline_after_current_word()
            && matches!(self.peek_at(1).kind, TokenKind::Dot)
    }

    /// Whether the cursor sits on an optional member access (`?field`).
    ///
    /// EDGE: leaves retired `? :` ternaries (including complex then-branches)
    /// to the conditional tier via `retired_question_colon_ahead` so it reports
    /// `E0383` instead of claiming an optional member and stranding the colon.
    pub(super) fn at_optional_member(&self) -> bool {
        self.check(&TokenKind::Question)
            && !self.raw_newline_after_current_word()
            && self.peek_is_member_ident_at(1)
            && !self.retired_question_colon_ahead()
    }

    /// Whether the cursor sits on a non-null member access (`!field`).
    ///
    /// EDGE: leaves bare `x!` before a terminator or newline to `PostfixBangUnwrapRejected`.
    pub(super) fn at_non_null_member(&self) -> bool {
        self.check(&TokenKind::Bang)
            && !self.bang_eq_ascii_pair()
            && !self.raw_newline_after_current_word()
            && self.peek_is_member_ident_at(1)
    }

    /// Reject retired `?.` / `!.` with `E1888` and recover as a dotless member chain.
    pub(super) fn parse_retired_dotted_member(
        &mut self,
        start: Span,
        object: Expr,
        family: PostfixFamily,
    ) -> Result<Expr, ParseError> {
        let op_start = self.current_span();
        self.advance();
        let dot_span = self.current_span();
        self.advance();
        let (operator, replacement) = match family {
            PostfixFamily::Optional => ("?.", "?"),
            PostfixFamily::NonNull => ("!.", "!"),
        };
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::DottedAccessOperatorRetired,
                ParseErrorKind::ExpressionInvalid,
                op_start.merge(dot_span),
            )
            .with_arg("operator", operator)
            .with_arg("replacement", replacement),
        );
        let member = self.parse_member_ident()?;
        let kind = match family {
            PostfixFamily::Optional => ExprKind::OptionalChain(OptionalChainExpr {
                object: Box::new(object),
                chain: OptionalChainKind::Member(member),
            }),
            PostfixFamily::NonNull => ExprKind::NonNull(NonNullExpr {
                object: Box::new(object),
                chain: NonNullKind::Member(member),
            }),
        };
        Ok(self.postfix_expr(start, kind))
    }

    /// Parse the payload after a recognized optional or non-null postfix opener.
    ///
    /// The cursor is on `?`, `!`, or a combined token such as `?[` or `!(`; `family` and
    /// `payload` must match it because this helper advances without rechecking.
    /// Member names use contextual member grammar; index and call payloads own
    /// their closing delimiter. Both call families disallow template labels.
    /// The syntax family is preserved for later nullability/argument checking.
    pub(super) fn parse_postfix_payload(
        &mut self,
        start: Span,
        object: Expr,
        family: PostfixFamily,
        payload: PostfixPayload,
    ) -> Result<Expr, ParseError> {
        self.advance();
        match family {
            PostfixFamily::Optional => {
                let chain = match payload {
                    PostfixPayload::Member => OptionalChainKind::Member(self.parse_member_ident()?),
                    PostfixPayload::Index => {
                        let index = Box::new(self.parse_expression()?);
                        self.expect_issue(&TokenKind::RBracket, DiagnosticId::OptionalIndexEnd)?;
                        OptionalChainKind::Index(index)
                    }
                    PostfixPayload::Call => {
                        let args = self.parse_argument_list(false)?;
                        self.expect_issue(
                            &TokenKind::RParen,
                            DiagnosticId::OptionalCallArgumentsEnd,
                        )?;
                        OptionalChainKind::Call(args)
                    }
                };
                Ok(self.postfix_expr(
                    start,
                    ExprKind::OptionalChain(OptionalChainExpr {
                        object: Box::new(object),
                        chain,
                    }),
                ))
            }
            PostfixFamily::NonNull => {
                let chain = match payload {
                    PostfixPayload::Member => NonNullKind::Member(self.parse_member_ident()?),
                    PostfixPayload::Index => {
                        let index = Box::new(self.parse_expression()?);
                        self.expect_issue(&TokenKind::RBracket, DiagnosticId::NotNullIndexEnd)?;
                        NonNullKind::Index(index)
                    }
                    PostfixPayload::Call => {
                        let args = self.parse_argument_list(false)?;
                        self.expect_issue(
                            &TokenKind::RParen,
                            DiagnosticId::NotNullCallArgumentsEnd,
                        )?;
                        NonNullKind::Call(args)
                    }
                };
                Ok(self.postfix_expr(
                    start,
                    ExprKind::NonNull(NonNullExpr {
                        object: Box::new(object),
                        chain,
                    }),
                ))
            }
        }
    }

    /// Consume the type-ascription suffix and wrap the operand with a full type.
    ///
    /// The cursor is on `∷`. This records `Verte` without proving that the operand
    /// has the stated type; checking and constructor interpretation happen later.
    pub(super) fn parse_ascription_postfix(
        &mut self,
        start: Span,
        expr: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let ty = self.parse_type()?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Ascribe(AscribeExpr {
                expr: Box::new(expr),
                ty,
            }),
        ))
    }

    /// Attach `↦` or `↠` with a type target, optional hint and unary-tight default.
    pub(super) fn parse_conversion_postfix(
        &mut self,
        operand: Expr,
        span_start: Span,
    ) -> Result<Expr, ParseError> {
        if self.check(&TokenKind::ConversioShaped) {
            let operator_span = self.peek().span;
            self.shaped_operator_spans.push(operator_span);
            self.advance();
            let (target, via, recovery, span) = self.parse_conversion_type_tail(span_start)?;
            return Ok(Expr {
                id: self.next_id(),
                kind: ExprKind::ShapedConversion(ShapedConversionExpr {
                    operator_span,
                    expr: Box::new(operand),
                    target,
                    via,
                    recovery,
                }),
                span,
            });
        }
        self.advance();
        let tail = self.parse_conversion_tail(span_start)?;
        let span = tail.span;
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Conversion(ConversionExpr {
                expr: Box::new(operand),
                target: tail.target,
                via: tail.via,
                recovery: tail.recovery,
            }),
            span,
        })
    }

    /// Parse a conversion tail once the `↦` has been advanced past: the target,
    /// the retired-hint check, the optional `via` hint, the `⇥` and `vel`
    /// refusals, and the optional `⊥` default. Shared by the postfix expression
    /// form and the `itera` head-binder tail; `span_start` is what the tail's
    /// span extends from (the operand for the expression form, the `↦` itself
    /// for a head binder).
    pub(crate) fn parse_conversion_tail(
        &mut self,
        span_start: Span,
    ) -> Result<ConversionTail, ParseError> {
        let (target, via, recovery, span) = self.parse_conversion_type_tail(span_start)?;
        Ok(ConversionTail {
            target: ConversionTarget::Explicit(target),
            via,
            recovery,
            span,
        })
    }

    /// Parse the shared scalar and shaped conversion type tail.
    pub(super) fn parse_conversion_type_tail(
        &mut self,
        span_start: Span,
    ) -> Result<(TypeExpr, Option<PolicyClause>, Option<Box<Expr>>, Span), ParseError> {
        let previous_allows_via = self.conversion_rhs_allows_via_at;
        self.conversion_rhs_allows_via_at = Some(self.expression_contexts);
        let target_result = self.parse_conversion_target_type();
        self.conversion_rhs_allows_via_at = previous_allows_via;
        let target_ty = target_result?;
        self.reject_retired_conversion_hint(&target_ty)?;
        let via = self.parse_policy_clause()?;
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let recovery = self.parse_inline_default()?;
        if self.check_keyword_ident(TokenKind::Vel) || self.check(&TokenKind::Coalesce) {
            return Err(self.invalid_expression_error(DiagnosticId::ConversionRecoveryUsesCoalesce));
        }
        let span = span_start.merge(self.previous_span());
        Ok((target_ty, via, recovery, span))
    }

    /// Reject retired hint spellings on an explicit `↦` target.
    ///
    /// A conversion hint belongs in a `via` clause, not a type argument. Two
    /// retired spellings get a specific diagnostic pointing at the
    /// clause: the hint as a further type argument of the scalar head
    /// (`ascii<N, hex>`) and the hint as a bracketed tail
    /// after the target (`list<b8, magnitudo 16><le>`). The wrapped numeric spelling
    /// (`int<u32, Bits>`) is rejected earlier, in type position, as a whole.
    ///
    /// WHY: only the scalar heads that ever took a hint are checked, so a
    /// user type named `Code` or `Bits` stays a legal type argument
    /// (`↦ list<Code>`).
    pub(super) fn reject_retired_conversion_hint(
        &mut self,
        ty: &TypeExpr,
    ) -> Result<(), ParseError> {
        if let Some(span) = self.retired_type_argument_hint(ty) {
            return Err(ParseError::from_id(
                DiagnosticId::ConversionHintTypeArgument,
                ParseErrorKind::ExpressionInvalid,
                span,
            ));
        }
        if self.check(&TokenKind::LtAscii) {
            let span = self.current_span();
            let checkpoint = self.checkpoint();
            self.advance();
            let is_hint_tail = matches!(
                self.peek().kind,
                TokenKind::Ident(sym)
                    if radix_types::numeric_width::is_conversio_radix_hint(
                        self.interner.resolve(sym)
                    )
            ) && matches!(self.peek_at(1).kind, TokenKind::GtAscii);
            if is_hint_tail {
                return Err(ParseError::from_id(
                    DiagnosticId::ConversionHintTailArgument,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                ));
            }
            self.restore(checkpoint);
        }
        Ok(())
    }

    /// Find the first retired hint argument of a supported scalar target head.
    ///
    /// `None` means no recognized hint at the checked slots, including a target
    /// other than a named `ascii`. This is not general type validation.
    pub(super) fn retired_type_argument_hint(&self, ty: &TypeExpr) -> Option<Span> {
        let TypeExprKind::Named(head, args) = &ty.kind else {
            return None;
        };
        // Slot 1 of `ascii` is the capacity. The numeric heads never carry arguments
        // here: the wrapped numeric spelling is rejected in type position.
        let first_hint_slot = match ty.builtin_head {
            Some(radix_syntax::SyntaxBuiltinTypeHead::Ascii) => 1,
            Some(_) => return None,
            None => match radix_types::Primitive::from_name(self.interner.resolve(head.name))? {
                radix_types::Primitive::Ascii => 1,
                _ => return None,
            },
        };
        args.iter().skip(first_hint_slot).find_map(|arg| {
            let ident = match arg {
                GenericArgExpr::Name(ident) => ident,
                GenericArgExpr::Type(TypeExpr {
                    kind: TypeExprKind::Named(ident, inner),
                    ..
                }) if inner.is_empty() => ident,
                _ => return None,
            };
            radix_types::numeric_width::is_conversio_radix_hint(self.interner.resolve(ident.name))
                .then_some(ident.span)
        })
    }

    /// Parse the optional `via HINT` clause after a conversion target or value.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   `via_clause` := 'via' IDENTIFIER
    /// ```
    ///
    /// WHY: `via` is contextual (never reserved): real programs bind it as an
    /// ordinary name. It is claimed only on the same line as the conversion
    /// target, so a following statement that starts with the identifier `via`
    /// stays a new statement. The clause binds tighter than the `⊥` default:
    /// `x ↦ u32 via hex ⊥ 0` is `(x ↦ u32 via hex) ⊥ 0`. Whether the hint is
    /// known, and whether the target takes one, is semantic (lowering). `None`
    /// leaves the cursor unchanged; an authored `via` must have an identifier
    /// hint on that same line or it returns `conversio_via_missing_hint`.
    pub(crate) fn parse_policy_clause(&mut self) -> Result<Option<PolicyClause>, ParseError> {
        if !self.check_keyword_ident(TokenKind::Via) || self.raw_newline_before_next_word() {
            return Ok(None);
        }
        let via_span = self.current_span();
        self.advance();
        if !self.raw_newline_before_next_word()
            && let TokenKind::Ident(name) = self.peek().kind
        {
            let span = self.current_span();
            self.advance_non_keyword();
            let policy = self
                .keyword_claim_id(name)
                .and_then(ConversionPolicy::from_keyword_id);
            if policy.is_some() {
                self.record_deprecated_keyword_symbol(name, span);
            }
            return Ok(Some(PolicyClause {
                word: Ident { name, span },
                policy,
            }));
        }
        Err(ParseError::from_id(
            DiagnosticId::ConversionViaMissingHint,
            ParseErrorKind::ExpressionInvalid,
            via_span,
        ))
    }

    /// Parse an optional `⊥ default` into the `recovery` slot.
    ///
    /// Absence returns `None` without consumption. A present default is unary-tight;
    /// parentheses can widen it to a full expression.
    ///
    /// One expression either propagates or defaults, never both: a `⇥` after
    /// the default is rejected with `default_with_propagation`.
    pub(crate) fn parse_inline_default(&mut self) -> Result<Option<Box<Expr>>, ParseError> {
        if !self.eat(&TokenKind::UpTack) {
            return Ok(None);
        }
        let default = self.parse_unary_inner()?;
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultWithPropagation));
        }
        Ok(Some(Box::new(default)))
    }

    /// Recognize canonical built-in and width-sugar names that select a type target.
    ///
    /// Callers map reader surfaces first. This fixed syntactic set is not a name
    /// resolver: user-defined types are handled by capitalization/path heuristics.
    pub(super) fn is_conversion_type_keyword(name: &str) -> bool {
        if radix_types::numeric_width::is_numeric_width_type_sugar(name)
            || radix_types::numeric_width::complex_sugar_width_marker(name).is_some()
            || radix_types::numeric_width::vector_sugar_width_marker(name).is_some()
        {
            return true;
        }

        matches!(
            radix_types::BuiltinTypeHead::from_canonical_name(name),
            Some(
                radix_types::BuiltinTypeHead::Primitive(_)
                    | radix_types::BuiltinTypeHead::Collection(_)
                    | radix_types::BuiltinTypeHead::TensorFamily(
                        radix_types::TensorFamilyKind::Tensor
                            | radix_types::TensorFamilyKind::Vector
                            | radix_types::TensorFamilyKind::Matrix
                            | radix_types::TensorFamilyKind::Range
                            | radix_types::TensorFamilyKind::Sparse
                    )
                    | radix_types::BuiltinTypeHead::IntPolicy(
                        radix_types::IntPolicy::Saturating | radix_types::IntPolicy::Trapping
                    )
                    | radix_types::BuiltinTypeHead::Series
                    | radix_types::BuiltinTypeHead::Record
                    | radix_types::BuiltinTypeHead::Words
                    | radix_types::BuiltinTypeHead::Pages
                    | radix_types::BuiltinTypeHead::Complex
                    | radix_types::BuiltinTypeHead::Signed
                    | radix_types::BuiltinTypeHead::Unsigned
                    | radix_types::BuiltinTypeHead::Decimal
            )
        )
    }

    /// Use the first Unicode scalar's uppercase property as a nominal-type heuristic.
    ///
    /// Empty names return `false`; no declaration lookup is performed.
    pub(super) fn is_capitalized_type_name(name: &str) -> bool {
        name.chars().next().is_some_and(char::is_uppercase)
    }

    // PRIMARY EXPRESSIONS

    /// Recognize a reader-mapped numeric/vector width head immediately followed by `[`.
    ///
    /// This only selects type parsing; the bracket contents, expression-context
    /// restriction, and required empty construction braces are checked by its caller.
    pub(super) fn extent_constructor_head(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if self.peek_at(1).kind != TokenKind::LBracket {
            return false;
        }
        let name = self.interner.resolve(sym);
        let latin = self
            .reader_type_latin_keys
            .get(name)
            .map_or(name, String::as_str);
        // Raw-bits list sugar and complex width sugar have no extent constructor:
        // `lb8[0]` and `cf32[0]` remain ordinary indexing, never extent constructors.
        if radix_types::numeric_width::lista_sugar_width_marker(latin)
            .is_some_and(|marker| radix_types::BitsWidth::from_marker(marker).is_some())
            || radix_types::numeric_width::complex_sugar_width_marker(latin).is_some()
        {
            return false;
        }
        radix_types::numeric_width::is_numeric_width_type_sugar(latin)
            || radix_types::numeric_width::vector_sugar_width_marker(latin).is_some()
    }

    /// Long-form built-in type word followed by `<`: `tensor<..>`,
    /// `vector<..>`, `matrix<..>`, and `list<..>` (claimed only to refuse
    /// `list<T, size N> {}` by name). Only a claim candidate; the caller parses
    /// the type speculatively and keeps `<` as the ASCII comparison when the
    /// type does not parse (`vector < n`).
    pub(super) fn long_form_constructor_head(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if self.peek_at(1).kind != TokenKind::LtAscii {
            return false;
        }
        let name = self.interner.resolve(sym);
        let latin = self
            .reader_type_latin_keys
            .get(name)
            .map_or(name, String::as_str);
        matches!(
            radix_types::BuiltinTypeHead::from_canonical_name(latin),
            Some(
                radix_types::BuiltinTypeHead::TensorFamily(
                    radix_types::TensorFamilyKind::Tensor
                        | radix_types::TensorFamilyKind::Vector
                        | radix_types::TensorFamilyKind::Matrix
                ) | radix_types::BuiltinTypeHead::Collection(
                    radix_types::CollectionKind::List | radix_types::CollectionKind::Heap
                )
            )
        )
    }

    /// Try a long-form constructor type after the caller has recognized its head.
    ///
    /// A complete tensor/vector/matrix type commits without checking the following
    /// token; the caller then requires empty braces. Other parsed types commit
    /// only before `[` or `{}`. Any attempt that appended diagnostics is rejected.
    /// `None` restores token position, node allocation, and recorded diagnostics;
    /// resource-budget state and interning survive the discarded attempt.
    pub(super) fn try_parse_long_form_constructor_type(&mut self) -> Option<TypeExpr> {
        let checkpoint = self.checkpoint();
        let error_count = self.errors.len();
        match self.parse_type() {
            Ok(ty) if self.errors.len() == error_count && Self::is_extent_type(&ty) => Some(ty),
            // A collection word is claimed as `list<..> {}` or as the stated
            // bracket constructor `list<..> [ … ]`; anything else keeps `<`
            // as the ASCII comparison.
            Ok(ty)
                if self.errors.len() == error_count
                    && (self.check(&TokenKind::LBracket)
                        || (self.check(&TokenKind::LBrace)
                            && self.peek_at(1).kind == TokenKind::RBrace)) =>
            {
                Some(ty)
            }
            _ => {
                self.restore(checkpoint);
                None
            }
        }
    }

    /// Identify tensor, vector, or matrix syntax eligible for typed-zero construction.
    pub(super) fn is_extent_type(ty: &TypeExpr) -> bool {
        matches!(
            ty.kind,
            TypeExprKind::Tensor(..) | TypeExprKind::Vector(..) | TypeExprKind::Matrix(..)
        )
    }

    /// Return whether the current token claims a registry keyword identity.
    pub(crate) fn is_keyword_key(&self, id: radix_lexer::KeywordId) -> bool {
        self.is_keyword_key_at(0, id)
    }

    /// Return whether the token at `offset` claims a registry keyword identity.
    pub(crate) fn is_keyword_key_at(&self, offset: usize, id: radix_lexer::KeywordId) -> bool {
        matches!(self.peek_at(offset).kind, TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(id))
    }
}
