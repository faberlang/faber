use super::*;

impl Parser {
    /// Parse normal-result `→` and alternate-exit `⇥` annotations, in that order.
    ///
    /// Each `None` means that arrow/type pair was absent, not an inferred type
    /// already computed. A present arrow requires a type and propagates its errors.
    /// This helper neither requires nor consumes the following closure-body marker.
    pub(super) fn parse_optional_closure_signature(
        &mut self,
    ) -> Result<(Option<TypeExpr>, Option<TypeExpr>), ParseError> {
        let ret = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let err = if self.eat(&TokenKind::ExitArrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        Ok((ret, err))
    }

    // SPECIAL EXPRESSION FORMS

    /// Parse a function-call argument list after `(` has been consumed.
    ///
    /// The cursor is the first argument or `)`. An empty vector means no
    /// arguments were read; EOF also ends the loop, so the caller must require
    /// `)`. This helper leaves that delimiter unconsumed and preserves order.
    /// `allows_template_labels` must be true only for a direct string or forma
    /// literal callee; optional/non-null calls pass false.
    ///
    /// A label precedes an optional axis/access marker, then optional `sparge`,
    /// then the full value expression. Axis and access markers are mutually
    /// exclusive in the produced `Argument`; absent labels/modes are `None`.
    /// Marker applicability and spread value types are checked semantically.
    ///
    /// # Errors
    ///
    /// Rejects labels on non-template calls, duplicate labels, labeled spreads,
    /// `name = value` in place of a label, malformed separators, and value errors.
    /// Unlabeled spreads remain syntactically valid. A failure may leave the
    /// attempted argument prefix consumed; callers own recovery and the closing delimiter.
    pub(crate) fn parse_argument_list(
        &mut self,
        allows_template_labels: bool,
    ) -> Result<Vec<Argument>, ParseError> {
        let mut args = Vec::new();
        let mut labels = HashSet::new();

        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let start = self.current_span();
            let labeled = if self.argument_label_start() {
                let label = self.parse_contextual_ident(KeywordOwner::DeclarationName)?;
                let label_span = label.span;
                if !allows_template_labels {
                    return Err(ParseError::from_id(
                        DiagnosticId::ParseLabeledActualNotTemplateCall,
                        ParseErrorKind::Expected,
                        label_span,
                    )
                    .with_arg("label", self.interner.resolve(label.name).to_owned()));
                }
                self.expect_issue(&TokenKind::Colon, DiagnosticId::ArgumentLabelSeparator)?;
                Some((label.name, label_span))
            } else {
                None
            };

            // Claim axis before access modes so one argument never records
            // both markers; the remaining expression still uses normal grammar.
            let axis = self.parse_axis_marker();
            let marker = if axis {
                None
            } else {
                self.parse_argument_marker()
            };
            let spread = self.eat_keyword_ident(TokenKind::Sparge);
            if let Some((_, label_span)) = labeled
                && spread
            {
                return Err(ParseError::from_id(
                    DiagnosticId::LabeledActualSpreadUnsupported,
                    ParseErrorKind::Expected,
                    label_span,
                ));
            }

            if self.argument_bind_start() {
                let bind_span = self.peek_at(1).span;
                let label = match self.peek().kind {
                    TokenKind::Ident(symbol) => self.interner.resolve(symbol).to_owned(),
                    TokenKind::Tag => "tag".to_owned(),
                    _ => String::new(),
                };
                return Err(ParseError::from_id(
                    DiagnosticId::LabelBindDistinction,
                    ParseErrorKind::Expected,
                    bind_span,
                )
                .with_arg("label", label)
                .with_arg("label_operator", ":")
                .with_arg("binding_operator", "="));
            }

            if let Some((label, label_span)) = labeled
                && !labels.insert(label)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::DuplicateTupleElementLabel,
                    ParseErrorKind::Expected,
                    label_span,
                )
                .with_arg("label", self.interner.resolve(label).to_owned()));
            }

            if self.at_retired_closure_head(true) {
                return Err(self.invalid_expression_error(DiagnosticId::ClosureHeadRetired));
            }
            let value = Box::new(self.parse_expression()?);
            let span = start.merge(self.previous_span());
            args.push(Argument {
                label: labeled.map(|(name, _)| name),
                is_spread: spread,
                marker,
                axis,
                value,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RParen, "call_arguments")? {
                break;
            }
        }

        Ok(args)
    }

    /// Parse an optional contextual call-site access request into a `TypeMode`.
    ///
    /// Claims `De`, `Varia`, `Own`, or `Copy` keyword identities; `Varia` maps to
    /// `TypeMode::Mut`. The operand lookahead must succeed and must not see a
    /// compact-closure signature/body marker after the candidate parameter name.
    /// `None` consumes nothing; `Some(mode)` consumes only the marker word.
    pub(super) fn parse_argument_marker(&mut self) -> Option<TypeMode> {
        let mode = if self.check_keyword_ident(TokenKind::De) {
            TypeMode::Ref
        } else if self.check_keyword_ident(TokenKind::Varia) {
            TypeMode::Mut
        } else if self.check_keyword_ident(TokenKind::Own) {
            TypeMode::Own
        } else if self.check_keyword_ident(TokenKind::Copy) {
            // Preserve the authored access request for semantic checking,
            // rather than treating the marker word as the argument value.
            TypeMode::Copy
        } else {
            return None;
        };
        if !self.marker_word_precedes_operand() {
            return None;
        }
        self.advance();
        Some(mode)
    }

    /// Parse an optional value-side marker (`copy x`, `own x`) at the start of
    /// an initializer or assignment right side.
    ///
    /// The word is a marker only when an operand follows, exactly as at a call
    /// argument (`copy` and `own` stay contextual: a binding named `copy` with
    /// no operand after it is still an identifier). `allowed` restricts the
    /// markers claimed here; `None` claims `copy` and `own` (declaration
    /// initializers), `Some(mode)` claims only that mode (assignment). The return
    /// value is the claimed mode, or `None` with no consumption when absent,
    /// disallowed, or not followed by a recognized operand. This helper cannot
    /// diagnose invalid marker usage; semantic checking sees the retained mode.
    pub(crate) fn parse_value_marker(&mut self, allowed: Option<TypeMode>) -> Option<TypeMode> {
        let mode = if self.check_keyword_ident(TokenKind::Copy) {
            TypeMode::Copy
        } else if self.check_keyword_ident(TokenKind::Own) {
            TypeMode::Own
        } else {
            return None;
        };
        if allowed.is_some_and(|only| only != mode) || !self.marker_word_precedes_operand() {
            return None;
        }
        self.advance();
        Some(mode)
    }

    /// Parse the `axis` marker word before a call argument or a parameter
    /// type (`t.mean(axis 1)`, `axis int a`).
    ///
    /// Uses the same operand lookahead in parameter and argument lists, including
    /// the compact-closure exclusion. `true` consumes exactly the marker word;
    /// `false` consumes nothing, leaving an ordinary name available to the caller.
    /// This records syntax only; it does not validate the axis or parameter type.
    pub(crate) fn parse_axis_marker(&mut self) -> bool {
        if !self.check_keyword_ident(TokenKind::Axis) || !self.marker_word_precedes_operand() {
            return false;
        }
        self.advance();
        true
    }

    /// Whether the marker word is followed by a recognized operand start rather
    /// than a candidate compact-closure head ending in `∴` or `→`.
    ///
    /// A negative integer literal counts as an operand when the sign is glued
    /// to the digits and separated from the word by whitespace (`axis -1`);
    /// `axis - 1` and `axis-1` stay a binary subtraction of the word. In that
    /// negative form the closure head sits after the integer (`peek_at(3)`).
    ///
    /// An identifier carrying an infix operator word (`vel`, `et`, `aut`) is not
    /// an operand start: it applies to the word itself (`copy vel 8`), which
    /// then stays an ordinary name.
    pub(super) fn marker_word_precedes_operand(&self) -> bool {
        if matches!(self.peek_at(1).kind, TokenKind::Minus)
            && matches!(self.peek_at(2).kind, TokenKind::Integer(_))
        {
            let word = self.peek_at(0).span;
            let minus = self.peek_at(1).span;
            let integer = self.peek_at(2).span;
            return word.end < minus.start
                && minus.end == integer.start
                && !matches!(
                    self.peek_at(3).kind,
                    TokenKind::Therefore | TokenKind::Arrow
                );
        }
        // A glued bracket indexes the contextual name itself, rather than starting
        // an array operand for an access marker (`copy[0]` versus `copy [0]`).
        if matches!(self.peek_at(1).kind, TokenKind::LBracket)
            && self.peek_at(0).span.end == self.peek_at(1).span.start
        {
            return false;
        }
        // An identifier that carries an infix operator word (`vel`, `et`, `aut`)
        // continues the marker word's own expression (`copy coalesce 8`) rather
        // than opening its operand, so the word stays an ordinary name.
        let starts_operand = match self.peek_at(1).kind {
            TokenKind::Ident(_) => !self.is_infix_operator_ident_at(1),
            TokenKind::Tag
            | TokenKind::Integer(_)
            | TokenKind::Infinity
            | TokenKind::FloatText { .. }
            | TokenKind::MathAtom(_)
            | TokenKind::String(_)
            | TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::Sparge => true,
            _ => false,
        };
        starts_operand
            && !matches!(
                self.peek_at(2).kind,
                TokenKind::Therefore | TokenKind::Arrow
            )
    }

    /// Whether the identifier at `offset` is the coalesce or a logical operator word.
    pub(super) fn is_infix_operator_ident_at(&self, offset: usize) -> bool {
        matches!(
            self.keyword_ident_at(offset),
            Some(TokenKind::Vel | TokenKind::Et | TokenKind::Aut)
        )
    }

    /// Recognize a label/name token followed by `:`, without claiming its keyword owner.
    pub(super) fn argument_label_start(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && self.peek_at(1).kind == TokenKind::Colon
    }

    /// Recognize `name =` in an argument slot for the label-versus-binding diagnostic.
    pub(super) fn argument_bind_start(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && self.peek_at(1).kind == TokenKind::Eq
    }

    /// Read a possibly empty element list after `[`, leaving `]` to the caller.
    ///
    /// Spread elements hold expressions; a leading `_` is a structural inference
    /// hole with its own span rather than an identifier expression. Ordinary
    /// entries recurse through full expression grammar and keep source order.
    /// Separators are checked here, but EOF requires the caller's missing-close error.
    pub(super) fn parse_array_elements(&mut self) -> Result<Vec<ArrayElement>, ParseError> {
        let mut elements = Vec::new();

        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            let marker = self.parse_value_marker(Some(TypeMode::Copy));
            if self.eat_keyword_ident(TokenKind::Sparge) {
                elements.push(ArrayElement::Spread {
                    marker,
                    expr: Box::new(self.parse_expression()?),
                });
            } else if marker.is_none() && matches!(self.peek().kind, TokenKind::Underscore(_)) {
                let span = self.current_span();
                self.advance();
                elements.push(ArrayElement::Infer(span));
            } else {
                elements.push(ArrayElement::Expr {
                    marker,
                    expr: Box::new(self.parse_expression()?),
                });
            }

            if !self.consume_item_separator(&TokenKind::RBracket, "array_elements")? {
                break;
            }
        }

        Ok(elements)
    }

    /// Parse the optional copy-with-changes source after a construction
    /// literal's closing `}`.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   construction-source := `ex` postfix-expr
    /// ```
    ///
    /// The source becomes the literal's last field (`ObjectKey::Spread`):
    /// every field the braces do not name is copied from it. The suffix must
    /// start on the closing brace's line, because a line-leading `ex` is the
    /// extraction statement (`ex p fixum x`). Exactly one source is legal, so
    /// a second same-line `ex` is `construction_source_repeated`.
    ///
    /// No suffix leaves `fields` unchanged. A successful suffix appends exactly
    /// one spread field with `value: None`; the source lives in the key payload.
    /// Postfix conversions are suppressed while parsing this source so a following
    /// `↦` belongs to the complete construction. The flag is restored before
    /// propagating any error, and no field is appended on failure.
    pub(super) fn parse_construction_source(
        &mut self,
        fields: &mut Vec<ObjectField>,
    ) -> Result<(), ParseError> {
        if !self.check_keyword_ident(TokenKind::Ex) || self.raw_newline_before_next_word() {
            return Ok(());
        }
        let start = self.current_span();
        self.advance();
        let previous = self.conversion_postfix_enabled;
        self.conversion_postfix_enabled = false;
        let parsed_source = self.parse_postfix_inner();
        self.conversion_postfix_enabled = previous;
        let source = parsed_source?;
        if self.check_keyword_ident(TokenKind::Ex) && !self.raw_newline_before_next_word() {
            return Err(ParseError::from_id(
                DiagnosticId::ConstructionSourceRepeated,
                ParseErrorKind::Unexpected,
                self.current_span(),
            ));
        }
        let span = start.merge(self.previous_span());
        fields.push(ObjectField {
            key: ObjectKey::Spread(Box::new(source)),
            op: None,
            value: None,
            via: None,
            recovery: None,
            span,
        });
        Ok(())
    }

    /// Read construction fields after `{`, leaving the closing brace to the caller.
    ///
    /// Identifier keys may omit `← value` / `↤ value` / legacy `= value`; `value: None`
    /// records shorthand for later name resolution. Quoted and computed keys require a
    /// field-value separator and a value. Computed keys retain expressions, not evaluated
    /// property names. Duplicate keys are retained in source order for later checking,
    /// not rejected here. A trailing construction source is handled separately after the
    /// closing brace.
    pub(super) fn parse_object_fields(&mut self) -> Result<Vec<ObjectField>, ParseError> {
        let mut fields = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.at_object_field_decl_recovery_boundary() {
                break;
            }
            let start = self.current_span();
            if let Some(error) = self.nested_await_refusal() {
                return Err(error);
            }

            // Construction copies use a trailing `ex source`, not a spread
            // field among overrides; keep the retired form's specific error.
            if self.check_keyword_ident(TokenKind::Sparge)
                && !Self::is_field_value_separator(&self.peek_at(1).kind)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructionSpreadRemoved,
                    ParseErrorKind::Unexpected,
                    start,
                ));
            } else if let TokenKind::String(s) = self.peek().kind {
                self.advance();
                let op = self.expect_field_value_separator()?;
                let (value, via, recovery) = self.parse_field_init_value(op)?;
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::String(s),
                    op: Some(op),
                    value: Some(value),
                    via,
                    recovery,
                    span,
                });
            } else if self.check(&TokenKind::LBracket) {
                self.advance();
                let key_expr = Box::new(self.parse_expression()?);
                self.expect_issue(&TokenKind::RBracket, DiagnosticId::ComputedKeyEnd)?;
                let op = self.expect_field_value_separator()?;
                let (value, via, recovery) = self.parse_field_init_value(op)?;
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::Computed(key_expr),
                    op: Some(op),
                    value: Some(value),
                    via,
                    recovery,
                    span,
                });
            } else {
                let ident = self.parse_ident()?;
                if self.check(&TokenKind::ConversioShapedAssign) {
                    return Err(self.expected_expression_error(DiagnosticId::FieldValueSeparator));
                }
                let (op, value, via, recovery) = if let Some(op) = self.eat_field_value_separator()
                {
                    let (value, via, recovery) = self.parse_field_init_value(op)?;
                    (Some(op), Some(value), via, recovery)
                } else {
                    (None, None, None, None)
                };
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::Ident(ident),
                    op,
                    value,
                    via,
                    recovery,
                    span,
                });
            }

            if self.at_object_field_decl_recovery_boundary() {
                break;
            }
            if !self.consume_item_separator(&TokenKind::RBrace, "object_fields")? {
                break;
            }
        }

        Ok(fields)
    }

    /// Whether the cursor sits on a new line at a top-level declaration boundary
    /// rather than a field name, so an unclosed constructor does not consume the
    /// next declaration.
    pub(super) fn at_object_field_decl_recovery_boundary(&self) -> bool {
        self.raw_newline_before_next_word()
            && self.at_space_expr_decl_boundary()
            && !Self::is_field_value_separator(&self.peek_at(1).kind)
            && !matches!(self.peek_at(1).kind, TokenKind::Comma | TokenKind::RBrace)
    }

    // JSON literal parser (bare `{` in expression position)
    //
    // The primary dispatch has already separated `name = value` fields from
    // quoted JSON members. This constant-only island does not call expression
    // grammar for values, so variables and Faber operators cannot leak into it.

    /// Finish `_ { field = value, … }` (or the bare `{ … }` form) once the
    /// opening brace is consumed: fields, closing brace, and the `Verte` node
    /// with an `Infer` target. `bare` is `true` for the bare literal, whose
    /// type slot was left out; that records `TypeFormLevel::BARE_LITERAL` so
    /// the checker can default it to a record, while the explicit `_ { … }`
    /// hole keeps `TypeFormLevel::LONG` and no bare-literal default.
    pub(super) fn finish_inferred_field_constructor(
        &mut self,
        hole_span: Span,
        bare: bool,
    ) -> Result<ExprKind, ParseError> {
        let mut fields = self.parse_object_fields()?;
        self.expect_issue(
            &TokenKind::RBrace,
            DiagnosticId::InferredFieldConstructorEnd,
        )?;
        self.parse_construction_source(&mut fields)?;
        let object = Expr {
            id: self.next_id(),
            kind: ExprKind::Object(ObjectExpr { fields }),
            span: hole_span.merge(self.previous_span()),
        };
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Infer,
            builtin_head: None,
            span: hole_span,
            form: if bare {
                TypeFormLevel::BARE_LITERAL
            } else {
                TypeFormLevel::LONG
            },
            iuncta_label: None,
        };
        Ok(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(object),
            ty,
        }))
    }

    /// Keyed-entries lookahead for the `{` at the cursor: the first member
    /// token is a quoted key followed by `:`. That is JSON member grammar, so
    /// the block is the bare literal of the stated keyed constructor; the
    /// `name = value` field form stays with the typed-constructor lookahead.
    pub(super) fn looks_like_keyed_constructor_entries(&self) -> bool {
        matches!(self.peek().kind, TokenKind::LBrace)
            && matches!(self.peek_at(1).kind, TokenKind::String(_))
            && matches!(self.peek_at(2).kind, TokenKind::Colon)
    }

    /// Empty braces after an iteration source introduce its body, not an empty
    /// typed constructor. Parentheses preserve an empty constructor in that slot.
    pub(super) fn empty_brace_starts_loop_body(&self) -> bool {
        self.sort_body_barred_at == Some(self.expression_contexts)
            && self.check(&TokenKind::LBrace)
            && self.peek_at(1).kind == TokenKind::RBrace
    }

    /// Whether the current expression depth reserves `{` for an enclosing
    /// statement's body block (`if`, `while`, `for`, `switch`, `guard`).
    pub(super) fn typed_constructor_brace_barred(&self) -> bool {
        self.block_brace_barred_at == Some(self.expression_contexts)
    }

    /// Whether a token is a legal runtime construction field-value separator:
    /// canonical `←`, conversion-directed `↤`, or legacy `=`.
    pub(super) fn is_field_value_separator(kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Assign | TokenKind::ConversioAssign | TokenKind::Eq
        )
    }

    /// Consume a runtime construction field-value separator (`←`, `↤`, or legacy `=`)
    /// if present at the cursor.
    pub(super) fn eat_field_value_separator(&mut self) -> Option<FieldInitOp> {
        let op = match self.peek().kind {
            TokenKind::Assign => FieldInitOp::Assign,
            TokenKind::ConversioAssign => FieldInitOp::ConversionAssign,
            TokenKind::Eq => FieldInitOp::LegacyEq,
            _ => return None,
        };
        self.advance();
        Some(op)
    }

    /// Apply field-list lookahead at the current brace, without consuming it.
    pub(super) fn looks_like_typed_constructor_fields(&self) -> bool {
        self.looks_like_typed_constructor_fields_at(0)
    }

    /// Test field-list starts after an assumed `{` at non-trivia offset `brace`.
    ///
    /// The caller must establish the brace. This only inspects the following
    /// tokens: empty braces, a retired spread, or an identifier/string plus
    /// `←`, `↤`, or legacy `=`. A field followed by `↞` also claims the block
    /// here so it is rejected as a field initializer, not split into a separate block.
    /// Lookahead is narrower than
    /// `parse_object_fields`, which can parse shorthand and computed keys after
    /// constructor dispatch has committed.
    pub(crate) fn looks_like_typed_constructor_fields_at(&self, brace: usize) -> bool {
        // A leading `sparge` routes here so retired construction spread gets
        // its named diagnostic instead of a generic parse error.
        matches!(self.peek_at(brace + 1).kind, TokenKind::RBrace)
            || self.keyword_ident_at(brace + 1) == Some(TokenKind::Sparge)
            || matches!(
                self.peek_at(brace + 1).kind,
                TokenKind::Ident(_) | TokenKind::String(_)
            ) && (Self::is_field_value_separator(&self.peek_at(brace + 2).kind)
                || self.peek_at(brace + 2).kind == TokenKind::ConversioShapedAssign)
    }

    /// Require and consume `←`, `↤`, or legacy `=` for a construction field;
    /// `:` is not an alias.
    pub(super) fn expect_field_value_separator(&mut self) -> Result<FieldInitOp, ParseError> {
        if let Some(op) = self.eat_field_value_separator() {
            return Ok(op);
        }

        Err(self.expected_expression_error(DiagnosticId::FieldValueSeparator))
    }

    /// Parse the RHS (plus optional `via` / `⊥` tails on `↤`) of one runtime
    /// construction field initializer.
    pub(super) fn parse_field_init_value(
        &mut self,
        op: FieldInitOp,
    ) -> Result<(Box<Expr>, Option<PolicyClause>, Option<Box<Expr>>), ParseError> {
        if !matches!(op, FieldInitOp::ConversionAssign) {
            return Ok((Box::new(self.parse_expression()?), None, None));
        }
        let start = self.current_span();
        if self.expression_contexts == 0 {
            self.folded_operators = 0;
        }
        let previous_conversion_postfix_enabled = self.conversion_postfix_enabled;
        let previous_allows_via = self.conversion_rhs_allows_via_at;
        self.conversion_postfix_enabled = true;
        self.expression_contexts = self.expression_contexts.saturating_add(1);
        self.conversion_rhs_allows_via_at = Some(self.expression_contexts);
        let value_result = self.nested(
            ParseErrorKind::ExpressionInvalid,
            start,
            Self::parse_assignment_open,
        );
        self.expression_contexts = self.expression_contexts.saturating_sub(1);
        self.conversion_rhs_allows_via_at = previous_allows_via;
        self.conversion_postfix_enabled = previous_conversion_postfix_enabled;
        let value = Box::new(value_result?);

        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let via = self.parse_policy_clause()?;
        if via.is_some() && self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let recovery = self.parse_inline_default()?;
        if self.check(&TokenKind::UpTack) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultRequiresFailable));
        }
        Ok((value, via, recovery))
    }

    /// Parse `< typeArgument (, typeArgument)* >` after the opening `<` has been consumed.
    ///
    /// Uses `parse_explicit_type_argument`: bare names and bare natural literals
    /// retain `Type` shape, while explicit size lifts, shape tuples, and size
    /// arithmetic retain `Size` shape. The list is nonempty and this helper
    /// consumes `>`; missing/trailing separators or malformed arguments are errors.
    /// The speculative caller, not this helper, decides whether `(` follows.
    pub(super) fn finish_type_args_list(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        let mut args = Vec::new();
        loop {
            args.push(self.parse_explicit_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::CallTypeArgumentsEnd)?;
        Ok(args)
    }

    /// Parse a generic-head argument list `< arg (, arg)* >` for an applied
    /// constructor head (`Gen<3> { … }`).
    ///
    /// Mirrors generic-head parsing in type position: natural literals, shape
    /// tuples, explicit size lifts, and size arithmetic keep `Size` shape; other
    /// arguments keep `Type` shape. The list must be nonempty and consumes both
    /// angle delimiters. A constructor caller may discard errors speculatively.
    pub(super) fn parse_constructor_type_args(
        &mut self,
    ) -> Result<Vec<GenericArgExpr>, ParseError> {
        self.expect_issue(
            &TokenKind::LtAscii,
            DiagnosticId::ConstructorTypeArgumentsStart,
        )?;
        let mut args = Vec::new();
        loop {
            args.push(self.parse_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }
        self.expect_issue(
            &TokenKind::GtAscii,
            DiagnosticId::ConstructorTypeArgumentsEnd,
        )?;
        Ok(args)
    }

    /// Parse required call-site type arguments after speculative `<` lookahead.
    ///
    /// Consumes `<`, a nonempty argument list, and `>`. The postfix loop must
    /// separately check for `(` before committing; this helper does not require
    /// or consume the call opener. Errors are eligible for that caller's rollback.
    pub(super) fn parse_call_type_args(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        if !self.eat(&TokenKind::LtAscii) {
            return Err(self.expected_expression_error(DiagnosticId::CallTypeArgsStart));
        }
        self.finish_type_args_list()
    }

    /// Build an `Expected` diagnostic at the current token without consuming input.
    pub(crate) fn expected_expression_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, self.current_span())
    }

    /// Parse the claimed `scriptum("template", args...)` builtin without formatting it.
    ///
    /// The template must be a string token; subsequent positional expressions
    /// require commas and no trailing comma is accepted. Empty `args` means only
    /// the template was authored. The original keyword symbol is retained for
    /// presentation; template placeholder/argument agreement is checked later.
    pub(super) fn parse_format_call_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return Err(self.expected_expression_error(DiagnosticId::ExpectedFormatExpression));
        };
        self.expect_keyword_ident(TokenKind::Scriptum)?;
        self.expect_issue(&TokenKind::LParen, DiagnosticId::ScriptumStart)?;

        let template = self.parse_string()?;

        let mut args = Vec::new();
        loop {
            if !self.eat(&TokenKind::Comma) {
                if self.starts_item_list_entry() {
                    return Err(ParseError::from_id(
                        DiagnosticId::ItemListMissingSeparator,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    )
                    .with_arg("family", "item_list")
                    .with_arg("position", "scriptum_arguments")
                    .with_arg("expected", "comma between items"));
                }
                break;
            }
            let comma_span = self.previous_span();
            if self.check(&TokenKind::RParen) {
                return Err(ParseError::from_id(
                    DiagnosticId::ItemListTrailingComma,
                    ParseErrorKind::Expected,
                    comma_span,
                )
                .with_arg("family", "item_list")
                .with_arg("position", "scriptum_arguments"));
            }
            args.push(self.parse_expression()?);
        }

        self.expect_issue(&TokenKind::RParen, DiagnosticId::ScriptumEnd)?;

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::FormatCall(FormatCallExpr {
                symbol,
                template,
                args,
            }),
            span,
        })
    }

    /// FABER-2-SUNSET: the line-input form is deprecated; bare `lege` remains.
    /// Parse bare `lege`/`lineam` input syntax without performing input.
    ///
    /// Records the original keyword symbol and whether the line form was used.
    /// No parentheses are consumed here; any following call syntax belongs to
    /// the ordinary postfix loop. An unclaimed head returns an expected-word error.
    pub(super) fn parse_read_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return Err(self.expected_expression_error(DiagnosticId::ExpectedReadLineExpression));
        };
        let mut line_leading_trivia = Vec::new();
        let line = if self.eat_keyword_ident(TokenKind::Lineam) {
            true
        } else if self.eat_keyword_ident(TokenKind::Lege) {
            // `lege` takes `lineam` as an optional suffix: `lege lineam` is
            // one line read, bare `lege` reads all remaining input. Dropping
            // the suffix made `lege lineam` parse as a bare `lege` whose
            // first read claimed all of stdin.
            if self.options.edition < radix_diagnostics::Edition::Hyginus
                && self.check_keyword_ident(TokenKind::Lineam)
            {
                if let Some(comment) = self.parse_inline_comment() {
                    line_leading_trivia.push(radix_syntax::Trivia::CommentLine(comment));
                }
                line_leading_trivia.extend(self.parse_leading_trivia());
                self.eat_keyword_ident(TokenKind::Lineam)
            } else {
                false
            }
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::LegeLineam,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("lege", self.keyword_surface(radix_lexer::KeywordId::Lege))
            .with_arg(
                "lineam",
                self.keyword_surface(radix_lexer::KeywordId::Lineam),
            ));
        };

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Read(ReadExpr {
                symbol,
                is_line: line,
                line_leading_trivia,
                span,
            }),
            span,
        })
    }
}
