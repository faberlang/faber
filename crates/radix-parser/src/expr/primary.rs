use super::*;

impl Parser {
    /// Parse atoms and contextual expression forms before postfix chaining.
    ///
    /// Collection heads and compact closures are tested before ordinary names;
    /// long-form type speculation then separates typed-zero/collection constructors
    /// from comparisons. Within the name arm, keyword claims require the active
    /// reader identity and sometimes an adjacent opener, so ordinary calls/names
    /// are not all reserved by their spelling.
    ///
    /// Constructor dispatch is structural, never type-directed. `name = value`
    /// at the start of bare braces selects inferred fields; other bare braces,
    /// including `{}`, select constant JSON grammar. `_` constructors preserve an
    /// explicit type hole; bare fields additionally record the omitted-type form.
    /// `Verte` carries typed construction for later interpretation. Typed-zero
    /// heads are restricted by expression-context depth and require empty braces;
    /// those checks do not prove semantic store/type validity.
    ///
    /// Parentheses remain `Paren` nodes instead of being discarded, and keyword
    /// literals retain their authored identifier alongside the literal value.
    /// Recognized forms propagate their syntax errors; an unmatched token returns
    /// `expected_expression` rather than synthesizing a recovery expression.
    pub(super) fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        if self.check_keyword_ident(TokenKind::Magnitudo)
            && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && matches!(self.peek_at(2).kind, TokenKind::Dot)
        {
            let marker = self.current_span();
            self.advance();
            let base = self.parse_ident()?;
            self.advance();
            let member = self.parse_ident()?;
            let spelling = radix_types::spell_assoc_size(
                self.interner.resolve(base.name),
                self.interner.resolve(member.name),
            );
            let symbol = self.interner.intern_raw(&spelling);
            let span = marker.merge(member.span);
            let object = Expr {
                id: self.next_id(),
                span: base.span,
                kind: ExprKind::Ident(base),
            };
            return Ok(Expr {
                id: self.next_id(),
                span,
                kind: ExprKind::Member(MemberExpr {
                    size_projection: Some((marker, symbol)),
                    object: Box::new(object),
                    member,
                }),
            });
        }
        // Operator ruling 2026-12-04: `await` (la `exspecta`) is a statement-
        // boundary keyword, never a sub-expression operator, so a claim that
        // reaches the expression parser is refused by name (see
        // `nested_await_refusal`).
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        if let Some(error) = self.ungrouped_ubi_conditional_refusal() {
            return Err(error);
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Mapa)
            && self.keyword_ident_at(1) == Some(TokenKind::Ex)
        {
            return self.parse_map_expr();
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Scan)
            && matches!(
                self.keyword_ident_at(1),
                Some(TokenKind::Via | TokenKind::Ex)
            )
        {
            return self.parse_scan_expr();
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Reducta)
            && self.keyword_ident_at(1) == Some(TokenKind::Via)
        {
            return self.parse_reduce_expr();
        }
        if let Some(op) = match self.peek().kind {
            TokenKind::Sigma => Some(ReduceOp::Sum),
            TokenKind::Pi => Some(ReduceOp::Product),
            TokenKind::ForAll => Some(ReduceOp::All),
            TokenKind::Exists => Some(ReduceOp::Any),
            TokenKind::Minimum => Some(ReduceOp::Min),
            TokenKind::Maximum => Some(ReduceOp::Max),
            _ => None,
        } {
            let start = self.current_span();
            self.advance();
            return self.parse_reduce_after_op(start, ReductionOperator::Word(op), true);
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Reducta)
            && (matches!(
                self.keyword_ident_at(1),
                Some(
                    TokenKind::Ex
                        | TokenKind::De
                        | TokenKind::Ante
                        | TokenKind::Usque
                        | TokenKind::Ab
                )
            ) || self.is_keyword_key_at(1, radix_lexer::KeywordId::Retro))
        {
            return self.parse_carried_reduce_expr();
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Ordinata)
            && matches!(
                self.keyword_ident_at(1),
                Some(
                    TokenKind::Via
                        | TokenKind::Ex
                        | TokenKind::De
                        | TokenKind::Ab
                        | TokenKind::Ante
                        | TokenKind::Usque
                )
            )
        {
            return self.parse_sort_expr();
        }
        if let Some(head) = self.retired_reduction_expr_head() {
            return self.parse_retired_reduction_expr(head);
        }
        if self.at_retired_closure_head(false) {
            return Err(self.invalid_expression_error(DiagnosticId::ClosureHeadRetired));
        }

        if self.range_word_starts_implied_range() {
            if let TokenKind::Ident(sym) = self.peek().kind {
                return Err(ParseError::from_id(
                    DiagnosticId::RangeStartRequired,
                    ParseErrorKind::Expected,
                    self.current_span(),
                )
                .with_arg("keyword", self.interner.resolve(sym).to_owned()));
            }
            return Err(self.expected_expression_error(DiagnosticId::RangeStartRequired));
        }

        let start = self.current_span();
        let long_form_type = if self.long_form_constructor_head() {
            self.try_parse_long_form_constructor_type()
        } else {
            None
        };
        if long_form_type.is_some() || self.extent_constructor_head() {
            // Only the typed-zero heads are store-position-only; a `list<..>`
            // bracket constructor is a plain value expression at any depth.
            let typed_zero_head = self.extent_constructor_head()
                || long_form_type.as_ref().is_some_and(Self::is_extent_type);
            if self.expression_contexts > 1 && typed_zero_head {
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructorStorePositionOnly,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                ));
            }
            let long_form = long_form_type.is_some();
            let ty = match long_form_type {
                Some(ty) => ty,
                None => self.parse_type()?,
            };
            if matches!(
                ty.builtin_head,
                Some(radix_syntax::SyntaxBuiltinTypeHead::Heap)
            ) && self.check(&TokenKind::LBrace)
                && self.peek_at(1).kind == TokenKind::RBrace
            {
                self.advance();
                self.advance();
                return Ok(Expr {
                    id: self.next_id(),
                    kind: ExprKind::Construct(ty),
                    span: start.merge(self.previous_span()),
                });
            }
            // `list<T, size N> {}` is not claimed: only tensor, vector and matrix
            // types have a typed zero. A collection head followed by `[` is
            // the stated bracket constructor instead, with the element list
            // as its `verte` target.
            if long_form && !Self::is_extent_type(&ty) {
                if self.check(&TokenKind::LBracket) {
                    self.warn_unindented_postfix();
                    self.advance();
                    let elements = self.parse_array_elements()?;
                    self.expect_issue(
                        &TokenKind::RBracket,
                        DiagnosticId::TypedConstructorElementsEnd,
                    )?;
                    let array = Expr {
                        id: self.next_id(),
                        kind: ExprKind::Array(ArrayExpr { elements }),
                        span: ty.span.merge(self.previous_span()),
                    };
                    return Ok(Expr {
                        id: self.next_id(),
                        kind: ExprKind::Ascribe(AscribeExpr {
                            expr: Box::new(array),
                            ty,
                        }),
                        span: start.merge(self.previous_span()),
                    });
                }
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructorTypeNotClaimed,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                ));
            }
            if matches!(
                self.peek().kind,
                TokenKind::Plus
                    | TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::LParen
            ) {
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructorStorePositionOnly,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                ));
            }
            // The typed zero is written `Type {}`; the bare form is retired.
            if !(self.check(&TokenKind::LBrace) && self.peek_at(1).kind == TokenKind::RBrace) {
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructorRequiresEmptyBraces,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                ));
            }
            self.advance();
            self.advance();
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Construct(ty),
                span: start.merge(self.previous_span()),
            });
        }
        let id = self.next_id();

        // `regex /pattern/` (the locale's regex type word) and `_ /pattern/`:
        // the lexer emits `RegexString` only directly after the type word or
        // `_`, so the pair claims this literal slot before any identifier or
        // inferred-expression handling. A `RegexString` anywhere else stays the
        // fallback arm's `expected expression` error. The explicit `regex`
        // form is the self-typed literal; `_ /pattern/` builds the
        // inferred-constructor hole — the same `Verte` node as `_ [ … ]` —
        // which requires an expected type from semantic checking.
        if matches!(
            self.peek().kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_)
        ) && let TokenKind::RegexString(pattern) = self.peek_at(1).kind
        {
            if matches!(self.peek().kind, TokenKind::Underscore(_)) {
                let hole_span = self.peek().span;
                self.advance();
                self.advance();
                let literal = Expr {
                    id: self.next_id(),
                    kind: ExprKind::Literal(Literal::Regex(pattern)),
                    span: hole_span.merge(self.previous_span()),
                };
                let ty = TypeExpr {
                    nullable: false,
                    mode: None,
                    kind: TypeExprKind::Infer,
                    builtin_head: None,
                    span: hole_span,
                    form: TypeFormLevel::LONG,
                    iuncta_label: None,
                };
                return Ok(Expr {
                    id,
                    kind: ExprKind::Ascribe(AscribeExpr {
                        expr: Box::new(literal),
                        ty,
                    }),
                    span: start.merge(self.previous_span()),
                });
            }
            self.advance();
            self.advance();
            return Ok(Expr {
                id,
                kind: ExprKind::Literal(Literal::Regex(pattern)),
                span: start.merge(self.previous_span()),
            });
        }

        let kind = match self.peek().kind.clone() {
            TokenKind::Integer(n) => {
                let tok_span = self.peek().span;
                self.advance();
                if let Some(&text) = self
                    .authored_int_spellings
                    .get(&(tok_span.start, tok_span.end))
                {
                    ExprKind::Literal(Literal::IntText { value: n, text })
                } else {
                    ExprKind::Literal(Literal::Int(n))
                }
            }
            TokenKind::BigInteger(text) => {
                self.advance();
                ExprKind::Literal(Literal::BigInt(text))
            }
            TokenKind::Infinity => {
                self.advance();
                ExprKind::Literal(Literal::Infinity)
            }
            TokenKind::FloatText { value, text } => {
                self.advance();
                ExprKind::Literal(Literal::FloatText { value, text })
            }
            TokenKind::MathAtom(atom) => {
                self.advance();
                let text = self.interner.intern(atom.digits());
                ExprKind::Literal(Literal::MathAtom { atom, text })
            }
            TokenKind::String(s) => {
                self.advance();
                ExprKind::Literal(Literal::String(s))
            }
            TokenKind::AsciiString(s) => {
                self.advance();
                ExprKind::Literal(Literal::Ascii(s))
            }
            TokenKind::BacktickString(s) => {
                self.advance();
                ExprKind::Literal(Literal::Template(s))
            }
            TokenKind::BytesString(s) => {
                self.advance();
                ExprKind::Literal(Literal::Bytes(s))
            }

            TokenKind::Ident(_) | TokenKind::Tag | TokenKind::Solum => {
                if self.space_member_expr_at == Some(self.expression_contexts)
                    && self.raw_newline_before_next_word()
                    && self.at_space_member_head()
                {
                    return Err(self.invalid_expression_error(DiagnosticId::ExpectedExpression));
                }
                // `iuncta` is tokenless, so the constructor slot claims the
                // spelling here — Latin text or a reader-pack surface.
                if self.check_keyword_ident(TokenKind::Iuncta) {
                    return self.parse_tuple_expr();
                }
                if self.check_keyword_ident(TokenKind::Ego) {
                    let ident = self.parse_primary_ident()?;
                    return Ok(Expr {
                        id,
                        kind: ExprKind::Self_(ident),
                        span: start.merge(self.previous_span()),
                    });
                }
                if self.check_keyword_ident(TokenKind::Praefixum) {
                    return self.parse_comptime_expr();
                }
                // `insere` (en `embed`) claims the spelling only directly
                // followed by a string literal, so `insere(21)` and bare
                // identifier uses keep their ordinary meaning. Whether an
                // embed is legal at this position is lowering's call.
                if self.check_keyword_ident(TokenKind::Insere)
                    && let TokenKind::String(path) = self.peek_at(1).kind
                {
                    return Ok(self.parse_embed_expr(path));
                }
                if self.check_keyword_ident(TokenKind::Functio)
                    && self.peek_at(1).kind == TokenKind::LParen
                {
                    return self.parse_anonymous_fn_expr();
                }
                // Capture boundary: `capta { ... }` claims the spelling only
                // in expression-primary position directly followed by a
                // block, so calls `capta(…)` and bare identifier uses keep
                // their ordinary meaning.
                if self.check_keyword_ident(TokenKind::Capta)
                    && self.peek_at(1).kind == TokenKind::LBrace
                {
                    return self.parse_trap_expr();
                }
                // Expression-form `ad` is blockless — a following `{` belongs
                // to the statement parser.
                if self.check_keyword_ident(TokenKind::Ad)
                    && matches!(
                        self.peek_at(1).kind,
                        TokenKind::AsciiString(_) | TokenKind::String(_)
                    )
                {
                    return self.parse_route_expr(false);
                }
                if self.at_open_route_expr() {
                    return self.parse_route_expr(true);
                }
                // `scriptum` is claimed only when followed by `(` so the
                // spelling stays usable as an ordinary identifier (`discerne
                // format { … }`). `lege`/`lineam` are bare value builtins.
                if self.check_keyword_ident(TokenKind::Scriptum)
                    && self.peek_at(1).kind == TokenKind::LParen
                {
                    return self.parse_format_call_expr();
                }
                if self.check_keyword_ident(TokenKind::Lege)
                    || (self.options.edition < radix_diagnostics::Edition::Hyginus
                        && self.check_keyword_ident(TokenKind::Lineam))
                {
                    return self.parse_read_expr();
                }
                if self.check_keyword_ident(TokenKind::Verum)
                    || self.check_keyword_ident(TokenKind::Falsum)
                    || self.check_keyword_ident(TokenKind::Nulla)
                    || self.check_keyword_ident(TokenKind::Tacet)
                {
                    let literal = if self.check_keyword_ident(TokenKind::Verum) {
                        Literal::Bool(true)
                    } else if self.check_keyword_ident(TokenKind::Falsum) {
                        Literal::Bool(false)
                    } else if self.check_keyword_ident(TokenKind::Nulla) {
                        Literal::Nil
                    } else {
                        Literal::Unit
                    };
                    self.record_deprecated_keyword_at_current();
                    let ident = self.parse_primary_ident()?;
                    return Ok(Expr {
                        id,
                        kind: ExprKind::KeywordLiteral(KeywordLiteralExpr { literal, ident }),
                        span: start.merge(self.previous_span()),
                    });
                }
                // The null value is `nulla`, distinct from the type `nihil`.
                // An unbound bare `nihil` in value position gets a named error,
                // not an unknown-identifier error. A call, member access or
                // constructor keeps the word usable as an ordinary name.
                if self.is_retired_null_value_spelling() {
                    return Err(self.retired_null_value_error());
                }
                let ident = self.parse_primary_ident()?;
                // Universal `NaN` value literal: identical in every locale pack
                // in the primary literal slot. A following `(` keeps `NaN(...)`
                // available as an ordinary call.
                if self.interner.resolve(ident.name) == "NaN"
                    && self.peek().kind != TokenKind::LParen
                {
                    ExprKind::KeywordLiteral(KeywordLiteralExpr {
                        literal: Literal::NaN,
                        ident,
                    })
                // Locale-aware `vacua` claim: the empty-collection marker
                // claims only through the pack-authoritative surface gate.
                // Under `la`/no-pack the registry-direct fallback lets the
                // Latin spelling claim; under a non-`la` pack only a spelling
                // the lexer recorded a latin key for (the pack's own `vacua`
                // row) claims — an undeclared Latin `vacua` stays an ordinary
                // identifier.
                } else if self.keyword_claim_id(ident.name) == Some(radix_lexer::KeywordId::Vacua) {
                    ExprKind::Empty(ident)
                } else if self.is_record_constructor_surface(ident.name)
                    && self.check(&TokenKind::LtAscii)
                    && self.record_constructor_head()
                {
                    self.parse_record_constructor(ident)?
                } else if self.is_point_constructor_surface(ident.name)
                    && self.check(&TokenKind::LtAscii)
                    && self.point_angle_followed_by_brace()
                {
                    self.parse_point_constructor(ident)?
                } else if let Some(constructor) =
                    self.try_parse_qualified_typed_constructor(&ident)?
                {
                    constructor
                } else if let Some(constructor) = self.try_parse_complex_call_constructor(&ident)? {
                    constructor
                } else if self.check(&TokenKind::LBrace)
                    && !self.typed_constructor_brace_barred()
                    && !self.empty_brace_starts_loop_body()
                    && self.looks_like_typed_constructor_fields()
                {
                    let type_span = ident.span;
                    self.advance();
                    let mut fields = self.parse_object_fields()?;
                    self.expect_issue(&TokenKind::RBrace, DiagnosticId::TypedConstructorFieldsEnd)?;
                    self.parse_construction_source(&mut fields)?;
                    let object = Expr {
                        id: self.next_id(),
                        kind: ExprKind::Object(ObjectExpr { fields }),
                        span: ident.span.merge(self.previous_span()),
                    };
                    let (kind, form) = if let Some(width) =
                        radix_types::numeric_width::complex_sugar_width_marker(
                            self.interner.resolve(ident.name),
                        ) {
                        let width = width.to_owned();
                        let elem = self.width_element_type_expr(&width, type_span);
                        (
                            TypeExprKind::Named(
                                self.keyword_ident(
                                    radix_types::BuiltinTypeHead::Complex.canonical_name(),
                                    type_span,
                                ),
                                vec![GenericArgExpr::Type(elem)],
                            ),
                            TypeFormLevel::SHORT,
                        )
                    } else {
                        (TypeExprKind::Named(ident, Vec::new()), TypeFormLevel::LONG)
                    };
                    let builtin_head = match &kind {
                        TypeExprKind::Named(head, _) => {
                            radix_types::BuiltinTypeHead::from_canonical_name(
                                self.interner.resolve(head.name),
                            )
                            .map(radix_types::BuiltinTypeHead::to_syntax)
                        }
                        _ => None,
                    };
                    let ty = TypeExpr {
                        nullable: false,
                        mode: None,
                        kind,
                        builtin_head,
                        span: type_span,
                        form,
                        iuncta_label: None,
                    };
                    ExprKind::Ascribe(AscribeExpr {
                        expr: Box::new(object),
                        ty,
                    })
                } else {
                    ExprKind::Ident(ident)
                }
            }

            // `_ { field = value, … }`: the inferred constructor. The hole
            // type before braces builds the expected type; it lowers to the
            // same `Verte` node as `Type { … }` with an `Infer` target.
            TokenKind::Underscore(_)
                if matches!(self.peek_at(1).kind, TokenKind::LBrace)
                    && self.looks_like_typed_constructor_fields_at(1) =>
            {
                let hole_span = self.peek().span;
                self.advance();
                self.advance();
                self.finish_inferred_field_constructor(hole_span, false)?
            }

            // Bare `name ← value` / `name ↤ value` / legacy `name = value` fields
            // imply an omitted type slot. Keep that authorship distinct from an
            // explicit `_ { … }` hole so checking can apply the bare record default
            // when needed.
            TokenKind::LBrace
                if matches!(self.peek_at(1).kind, TokenKind::Ident(_))
                    && Self::is_field_value_separator(&self.peek_at(2).kind) =>
            {
                let hole_span = self.peek().span;
                self.advance();
                self.finish_inferred_field_constructor(hole_span, true)?
            }

            // `_ [ a, b, … ]`: the inferred constructor with ELEMENTS. The
            // hole takes the expected bracket type (tuple, list); the checker
            // decides, and names the error when no type is expected.
            TokenKind::Underscore(_) if matches!(self.peek_at(1).kind, TokenKind::LBracket) => {
                let hole_span = self.peek().span;
                self.advance();
                self.warn_unindented_postfix();
                self.advance();
                let elements = self.parse_array_elements()?;
                self.expect_issue(
                    &TokenKind::RBracket,
                    DiagnosticId::InferredConstructorElementsEnd,
                )?;
                let array = Expr {
                    id: self.next_id(),
                    kind: ExprKind::Array(ArrayExpr { elements }),
                    span: hole_span.merge(self.previous_span()),
                };
                let ty = TypeExpr {
                    nullable: false,
                    mode: None,
                    kind: TypeExprKind::Infer,
                    builtin_head: None,
                    span: hole_span,
                    form: TypeFormLevel::LONG,
                    iuncta_label: None,
                };
                ExprKind::Ascribe(AscribeExpr {
                    expr: Box::new(array),
                    ty,
                })
            }

            // `_ { "key": value, … }`: the inferred constructor with ENTRIES.
            // The entries are the same constant JSON members the bare `{ … }`
            // literal takes; the hole target lets the checker pick the shape
            // from the expected type (a map builds what the bare literal
            // builds; any other type is a named error).
            TokenKind::Underscore(_)
                if matches!(self.peek_at(1).kind, TokenKind::LBrace)
                    && matches!(self.peek_at(2).kind, TokenKind::String(_))
                    && matches!(self.peek_at(3).kind, TokenKind::Colon) =>
            {
                let hole_span = self.peek().span;
                self.advance();
                self.advance();
                let literal = self.parse_json_literal()?;
                let object = Expr {
                    id: self.next_id(),
                    kind: literal,
                    span: hole_span.merge(self.previous_span()),
                };
                let ty = TypeExpr {
                    nullable: false,
                    mode: None,
                    kind: TypeExprKind::Infer,
                    builtin_head: None,
                    span: hole_span,
                    form: TypeFormLevel::LONG,
                    iuncta_label: None,
                };
                ExprKind::Ascribe(AscribeExpr {
                    expr: Box::new(object),
                    ty,
                })
            }

            TokenKind::LBracket => {
                self.advance();
                let elements = self.parse_array_elements()?;
                self.expect_issue(&TokenKind::RBracket, DiagnosticId::ArrayLiteralEnd)?;
                ExprKind::Array(ArrayExpr { elements })
            }

            // Braces not claimed as a bare `name = value` constructor enter
            // JSON grammar, including `{}`. Typed field construction is
            // already handled above and never enters this constant island.
            TokenKind::LBrace => {
                self.advance();
                self.parse_json_literal()?
            }

            TokenKind::LParen => {
                self.advance();
                self.paren_expr_depth += 1;
                let inner = self.parse_expression();
                self.paren_expr_depth -= 1;
                let inner = inner?;
                self.expect_issue(&TokenKind::RParen, DiagnosticId::ParenthesizedExpressionEnd)?;
                ExprKind::Paren(Box::new(inner))
            }

            TokenKind::LtAscii if self.ascii_arrow_pair(&TokenKind::LtAscii, &TokenKind::Minus) => {
                return self.ascii_arrow_expression("<-", "←");
            }
            TokenKind::Question => {
                return Err(self.invalid_expression_error(DiagnosticId::NameHoleInValuePosition));
            }
            _ => {
                return Err(self.invalid_expression_error(DiagnosticId::ExpectedExpression));
            }
        };

        let span = start.merge(self.previous_span());
        Ok(Expr { id, kind, span })
    }

    /// Claim a ratio constructor head through the reader's type spelling map.
    ///
    /// The English `record` surface maps to canonical `ratio`; unmapped names
    /// remain unchanged, so `record` under Latin is an ordinary identifier.
    pub(super) fn is_record_constructor_surface(&self, sym: Symbol) -> bool {
        let name = self.interner.resolve(sym);
        let latin = self
            .reader_type_latin_keys
            .get(name)
            .map_or(name, String::as_str);
        radix_types::BuiltinTypeHead::from_canonical_name(latin)
            == Some(radix_types::BuiltinTypeHead::Record)
    }

    /// Test a `ratio` constructor after its name, with `<` at the cursor.
    ///
    /// Commit only when tokens after `<` open a labeled element (identifier/tag
    /// then `:`), as required by `parse_record_type_argument`, or the whole-field
    /// hole (`*` then `>`) followed by construction braces. Anything else, such
    /// as `ratio < 5`, stays an ordinary name followed by operators.
    pub(super) fn record_constructor_head(&self) -> bool {
        (matches!(self.peek_at(1).kind, TokenKind::Ident(_) | TokenKind::Tag)
            && matches!(self.peek_at(2).kind, TokenKind::Colon))
            || (matches!(self.peek_at(1).kind, TokenKind::Star)
                && matches!(self.peek_at(2).kind, TokenKind::GtAscii)
                && matches!(self.peek_at(3).kind, TokenKind::LBrace))
    }

    /// Parse the ratio constructor claim: `ratio<label: T, …> { field = value, … }`
    /// or the whole-field-list hole `ratio<*> { field = value, … }`.
    ///
    /// The head is claimed only in this angle-bracket slot, so ordinary
    /// bindings named `ratio` (or a pack surface like `record`) remain
    /// ordinary identifiers. The head canonicalizes to its Latin identity so
    /// the constructed type matches the annotation path under any reader pack.
    pub(super) fn parse_record_constructor(&mut self, name: Ident) -> Result<ExprKind, ParseError> {
        let (name, head_kind) = self.classify_unqualified_type_head(name);
        let head_span = name.span;
        self.expect_issue(&TokenKind::LtAscii, DiagnosticId::RatioTypeArgumentsStart)?;

        let ty_kind = if self.check(&TokenKind::Star) {
            // `ratio<*>`: the whole field list is the hole, solved from the
            // braced shape; it stays the sole argument by construction.
            self.advance();
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::RatioTypeArgumentsEnd)?;
            TypeExprKind::FieldListHole
        } else {
            let mut type_args = Vec::new();
            let mut labels = HashSet::new();
            loop {
                type_args.push(GenericArgExpr::Type(
                    self.parse_record_type_argument(&mut labels)?,
                ));
                if !self.consume_item_separator(&TokenKind::GtAscii, "ratio_type_arguments")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::GtAscii, DiagnosticId::RatioTypeArgumentsEnd)?;
            TypeExprKind::Named(name, type_args)
        };
        let type_span = head_span.merge(self.previous_span());

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::RatioFieldsStart)?;
        let mut fields = self.parse_object_fields()?;
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::RatioFieldsEnd)?;
        self.parse_construction_source(&mut fields)?;

        let object = Expr {
            id: self.next_id(),
            kind: ExprKind::Object(ObjectExpr { fields }),
            span: type_span.merge(self.previous_span()),
        };
        let builtin_head = match &ty_kind {
            TypeExprKind::Named(_, _) => head_kind.map(radix_types::BuiltinTypeHead::to_syntax),
            _ => None,
        };
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind: ty_kind,
            builtin_head,
            span: type_span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        };
        Ok(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(object),
            ty,
        }))
    }

    /// Whether `sym` claims the contextual `punctum` / `point` constructor head.
    pub(crate) fn is_point_constructor_surface(&self, sym: radix_lexer::Symbol) -> bool {
        self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Punctum)
    }

    /// Whether `< ... >` after `punctum`/`point` closes directly before a constructor
    /// `{` that is not reserved for an enclosing statement or loop body.
    ///
    /// Preserves `point(x)`, `point<T>(x)` generic calls, and `point < y` comparisons.
    pub(super) fn point_angle_followed_by_brace(&self) -> bool {
        if !self.check(&TokenKind::LtAscii)
            || self.typed_constructor_brace_barred()
            || self.empty_brace_starts_loop_body()
        {
            return false;
        }
        let mut offset = 0usize;
        let mut angles = 0u32;
        let mut parens = 0u32;
        let mut brackets = 0u32;
        let mut braces = 0u32;
        loop {
            let kind = &self.peek_at(offset).kind;
            match kind {
                TokenKind::Eof | TokenKind::Semicolon | TokenKind::At => return false,
                TokenKind::LParen => parens = parens.saturating_add(1),
                TokenKind::RParen => {
                    if parens == 0 {
                        return false;
                    }
                    parens -= 1;
                }
                TokenKind::LBracket => brackets = brackets.saturating_add(1),
                TokenKind::RBracket => {
                    if brackets == 0 {
                        return false;
                    }
                    brackets -= 1;
                }
                TokenKind::LBrace => braces = braces.saturating_add(1),
                TokenKind::RBrace => {
                    if braces == 0 {
                        return false;
                    }
                    braces -= 1;
                }
                TokenKind::LtAscii if parens == 0 && brackets == 0 && braces == 0 => {
                    angles = angles.saturating_add(1);
                }
                TokenKind::GtAscii if parens == 0 && brackets == 0 && braces == 0 => {
                    if angles == 0 {
                        return false;
                    }
                    angles -= 1;
                    if angles == 0 {
                        return matches!(self.peek_at(offset + 1).kind, TokenKind::LBrace);
                    }
                }
                _ => {}
            }
            offset += 1;
            if offset > 2048 {
                return false;
            }
        }
    }

    /// Parse `punctum<space_expr> { field_list? } construction_source?`.
    pub(super) fn parse_point_constructor(&mut self, name: Ident) -> Result<ExprKind, ParseError> {
        let head_span = name.span;
        self.advance(); // consume `<`
        let space = self.parse_space_expr()?;
        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::TypeArgumentsEnd)?;
        let type_span = head_span.merge(self.previous_span());

        self.advance(); // consume `{`
        let mut fields = self.parse_object_fields()?;
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::TypeConstructorFieldsEnd)?;
        self.parse_construction_source(&mut fields)?;

        let object = Expr {
            id: self.next_id(),
            kind: ExprKind::Object(ObjectExpr { fields }),
            span: type_span.merge(self.previous_span()),
        };
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Point(Box::new(space)),
            builtin_head: None,
            span: type_span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        };
        Ok(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(object),
            ty,
        }))
    }

    /// Try an applied/qualified field constructor or a quoted-key typed constructor.
    ///
    /// `first` has already been consumed; the checkpoint begins after it so
    /// fallback can return the original name to ordinary postfix parsing. Dotted
    /// paths and generic arguments commit only when a recognized brace payload
    /// follows. `Ok(None)` restores the checkpoint; `Ok(Some(kind))` leaves outer
    /// expression ID/span allocation to the caller. Once braces are claimed,
    /// malformed fields, JSON, or a construction-source suffix return real errors.
    /// A simple unqualified `Type { field = value }` is deliberately left to the
    /// caller; a quoted-key form canonicalizes that simple head through type maps.
    pub(super) fn try_parse_qualified_typed_constructor(
        &mut self,
        first: &Ident,
    ) -> Result<Option<ExprKind>, ParseError> {
        let checkpoint = self.checkpoint();
        let mut path = vec![Ident {
            name: first.name,
            span: first.span,
        }];
        while self.eat(&TokenKind::Dot) {
            if !matches!(self.peek().kind, TokenKind::Ident(_)) {
                self.restore(checkpoint);
                return Ok(None);
            }
            path.push(self.parse_ident()?);
        }
        // Applied head (`Gen<3> { … }`, `pkg.Box<N> { … }`): the argument
        // list parses speculatively and survives only when a constructor
        // field block follows. Any other continuation restores, so `<`
        // stays owned by comparison (`a < b`) and generic call
        // (`f<T>(…)`) parsing.
        let mut type_params = Vec::new();
        if self.check(&TokenKind::LtAscii) {
            let args_checkpoint = self.checkpoint();
            match self.parse_constructor_type_args() {
                Ok(args) if self.check(&TokenKind::LBrace) => {
                    type_params = args;
                }
                _ => {
                    self.restore(args_checkpoint);
                }
            }
        }
        // `Type { "k": v, … }` is the stated keyed constructor: the same
        // `Verte`/JSON-literal node the ascription `{ "k": v } ∷ Type`
        // parses to. The quoted-key plus colon lookahead keeps the `=` field
        // form with the object-constructor branch below.
        let keyed_entries = self.looks_like_keyed_constructor_entries();
        if (path.len() == 1 && type_params.is_empty() && !keyed_entries)
            || !self.check(&TokenKind::LBrace)
            || (!keyed_entries && self.typed_constructor_brace_barred())
            || !(keyed_entries || self.looks_like_typed_constructor_fields())
        {
            self.restore(checkpoint);
            return Ok(None);
        }

        let mut type_span = path
            .first()
            .map(|segment| segment.span)
            .unwrap_or_default()
            .merge(path.last().map(|segment| segment.span).unwrap_or_default());
        if !type_params.is_empty() {
            type_span = type_span.merge(self.previous_span());
        }
        let object_start = self.current_span();
        self.advance();
        let (kind, builtin_head) = if path.len() == 1 {
            let head = path.remove(0);
            // Keep the authored head identifier and classify any reader built-in
            // head into `builtin_head` so semantic resolution can check user
            // bindings first. Qualified paths keep their authored namespace spelling.
            let (head, head_kind) = if keyed_entries
                || self
                    .reader_type_latin_keys
                    .get(self.interner.resolve(head.name))
                    .is_some_and(|key| {
                        radix_types::BuiltinTypeHead::from_canonical_name(key)
                            == Some(radix_types::BuiltinTypeHead::Complex)
                    })
                || radix_types::BuiltinTypeHead::from_canonical_name(
                    self.interner.resolve(head.name),
                ) == Some(radix_types::BuiltinTypeHead::Complex)
                || self
                    .reader_type_latin_keys
                    .get(self.interner.resolve(head.name))
                    .is_some_and(|key| {
                        radix_types::BuiltinTypeHead::from_canonical_name(key)
                            == Some(radix_types::BuiltinTypeHead::TensorFamily(
                                radix_types::TensorFamilyKind::Atomic,
                            ))
                    })
                || radix_types::BuiltinTypeHead::from_canonical_name(
                    self.interner.resolve(head.name),
                ) == Some(radix_types::BuiltinTypeHead::TensorFamily(
                    radix_types::TensorFamilyKind::Atomic,
                )) {
                self.classify_unqualified_type_head(head)
            } else {
                (head, None)
            };
            (
                TypeExprKind::Named(head, type_params),
                head_kind.map(radix_types::BuiltinTypeHead::to_syntax),
            )
        } else {
            (TypeExprKind::Qualified(path, type_params), None)
        };
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind,
            builtin_head,
            span: type_span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        };
        if keyed_entries {
            let literal = self.parse_json_literal()?;
            let source = Expr {
                id: self.next_id(),
                kind: literal,
                span: object_start.merge(self.previous_span()),
            };
            return Ok(Some(ExprKind::Ascribe(AscribeExpr {
                expr: Box::new(source),
                ty,
            })));
        }
        let mut fields = self.parse_object_fields()?;
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::TypeConstructorFieldsEnd)?;
        self.parse_construction_source(&mut fields)?;
        let object = Expr {
            id: self.next_id(),
            kind: ExprKind::Object(ObjectExpr { fields }),
            span: type_span.merge(self.previous_span()),
        };
        Ok(Some(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(object),
            ty,
        })))
    }

    /// Recover retired complex call constructors as `Verte(Iuncta([re, im]), ty)`.
    pub(super) fn try_parse_complex_call_constructor(
        &mut self,
        first: &Ident,
    ) -> Result<Option<ExprKind>, ParseError> {
        let name = self.interner.resolve(first.name).to_owned();
        if let Some(width) = radix_types::numeric_width::complex_sugar_width_marker(&name)
            && self.check(&TokenKind::LParen)
        {
            let width = width.to_owned();
            let elem = self.width_element_type_expr(&width, first.span);
            let ty = TypeExpr {
                nullable: false,
                mode: None,
                kind: TypeExprKind::Named(
                    self.keyword_ident(
                        radix_types::BuiltinTypeHead::Complex.canonical_name(),
                        first.span,
                    ),
                    vec![GenericArgExpr::Type(elem)],
                ),
                builtin_head: Some(radix_types::BuiltinTypeHead::Complex.to_syntax()),
                span: first.span,
                form: TypeFormLevel::SHORT,
                iuncta_label: None,
            };
            return self
                .finish_complex_call_args(first.span, ty, &name)
                .map(Some);
        }
        let is_complex_head = self.reader_type_latin_keys.get(&name).is_some_and(|key| {
            radix_types::BuiltinTypeHead::from_canonical_name(key)
                == Some(radix_types::BuiltinTypeHead::Complex)
        }) || radix_types::BuiltinTypeHead::from_canonical_name(&name)
            == Some(radix_types::BuiltinTypeHead::Complex);
        if !is_complex_head || !self.check(&TokenKind::LtAscii) {
            return Ok(None);
        }
        let checkpoint = self.checkpoint();
        let Ok(type_params) = self.parse_constructor_type_args() else {
            self.restore(checkpoint);
            return Ok(None);
        };
        if !self.check(&TokenKind::LParen) {
            self.restore(checkpoint);
            return Ok(None);
        }
        let type_span = first.span.merge(self.previous_span());
        let written_head = format!("{}<{}>", name, self.complex_call_type_args(&type_params));
        let (head, head_kind) = self.classify_unqualified_type_head(Ident {
            name: first.name,
            span: first.span,
        });
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(head, type_params),
            builtin_head: head_kind
                .or(Some(radix_types::BuiltinTypeHead::Complex))
                .map(radix_types::BuiltinTypeHead::to_syntax),
            span: type_span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        };
        self.finish_complex_call_args(type_span, ty, &written_head)
            .map(Some)
    }

    /// Render recognizable generic arguments for the retirement diagnostic.
    pub(super) fn complex_call_type_args(&self, args: &[GenericArgExpr]) -> String {
        args.iter()
            .map(|arg| match arg {
                GenericArgExpr::Name(name) => self.interner.resolve(name.name).to_owned(),
                GenericArgExpr::Type(ty) => match &ty.kind {
                    TypeExprKind::Named(name, args) => {
                        let name = self.interner.resolve(name.name);
                        if args.is_empty() {
                            name.to_owned()
                        } else {
                            format!("{}<{}>", name, self.complex_call_type_args(args))
                        }
                    }
                    TypeExprKind::ParamFloat { sign, exp, mant } => {
                        let mut dims = Vec::new();
                        if let Some(sign) = sign {
                            dims.push(self.complex_call_shape(sign));
                        }
                        dims.push(self.complex_call_shape(exp));
                        dims.push(self.complex_call_shape(mant));
                        let head = self
                            .tokens
                            .iter()
                            .find_map(|token| {
                                if token.span.start == ty.span.start {
                                    if let TokenKind::Ident(name) = token.kind {
                                        return Some(self.interner.resolve(name));
                                    }
                                }
                                None
                            })
                            .unwrap_or("…");
                        format!("{head}[{}]", dims.join(", "))
                    }
                    _ => "…".to_owned(),
                },
                GenericArgExpr::Size(shape) => self.complex_call_shape(shape),
                _ => "…".to_owned(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn complex_call_shape(&self, shape: &ShapeExpr) -> String {
        match shape {
            ShapeExpr::Infer => "_".to_owned(),
            ShapeExpr::Literal(value) => value.to_string(),
            ShapeExpr::Var(name) => self.interner.resolve(name.name).to_owned(),
            ShapeExpr::Add(value, n) => format!("{} + {n}", self.complex_call_shape(value)),
            ShapeExpr::Subtract(value, n) => format!("{} - {n}", self.complex_call_shape(value)),
            ShapeExpr::Divide(value, n) => format!("{} / {n}", self.complex_call_shape(value)),
            ShapeExpr::AddExpr(a, b) => format!(
                "{} + {}",
                self.complex_call_shape(a),
                self.complex_call_shape(b)
            ),
            ShapeExpr::SubtractExpr(a, b) => format!(
                "{} - {}",
                self.complex_call_shape(a),
                self.complex_call_shape(b)
            ),
            _ => "…".to_owned(),
        }
    }

    /// Consume `(re, im)` for a complex functional constructor and build `Verte(Iuncta, ty)`.
    pub(super) fn finish_complex_call_args(
        &mut self,
        start: Span,
        ty: TypeExpr,
        head: &str,
    ) -> Result<ExprKind, ParseError> {
        self.advance();
        let mut elements = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            elements.push(self.parse_expression()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_issue(&TokenKind::RParen, DiagnosticId::CallArgumentsEnd)?;
        let args_span = start.merge(self.previous_span());
        if !self.has_error(args_span, DiagnosticId::ComplexCallConstructorRetired) {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::ComplexCallConstructorRetired,
                    ParseErrorKind::ExpressionInvalid,
                    args_span,
                )
                .with_arg("issue", "complex_call_constructor_retired")
                .with_arg("form", format!("{head}(re, im)"))
                .with_arg("replacement", format!("{head} {{ re ← …, im ← … }}")),
            );
        }
        let tuple = Expr {
            id: self.next_id(),
            kind: ExprKind::Tuple(TupleExpr {
                type_args: Vec::new(),
                elements,
            }),
            span: args_span,
        };
        Ok(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(tuple),
            ty,
        }))
    }

    /// Build the retired-null error using the active reader's replacement value word.
    #[inline(never)]
    pub(super) fn retired_null_value_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::RetiredNullValueSpelling,
            ParseErrorKind::ExpressionInvalid,
            self.peek().span,
        )
        .with_arg("replacement", self.null_value_surface())
    }

    /// Build the retired-NaN value spelling error (`E1819`).
    #[inline(never)]
    pub(crate) fn retired_nan_value_error(&self, spelling: String) -> ParseError {
        ParseError::from_id(
            DiagnosticId::RetiredNanValueSpelling,
            ParseErrorKind::PatternInvalid,
            self.peek().span,
        )
        .with_arg("spelling", spelling)
    }

    /// Recognize bare Latin `nihil` as a retired null value, unless a value
    /// binding or parameter with that name has already been seen.
    ///
    /// Binding tracking is file-wide, not lexical scope resolution. A following
    /// call, member, brace, or angle opener also keeps the word usable as a name.
    pub(super) fn is_retired_null_value_spelling(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        self.is_null_type_surface(self.interner.resolve(sym))
            && !self
                .null_type_value_bindings
                .contains(self.interner.resolve(sym))
            && !matches!(
                self.peek_at(1).kind,
                TokenKind::LParen | TokenKind::Dot | TokenKind::LBrace | TokenKind::LtAscii
            )
    }

    /// Parse an ordinary primary name, preserving its authored spelling.
    pub(super) fn parse_primary_ident(&mut self) -> Result<Ident, ParseError> {
        self.parse_ident()
    }

    /// Parse `finge` with a nonempty variant path, optional fields, and optional ascription.
    ///
    /// The keyword has not yet been consumed. Omitted or empty field braces both
    /// produce an empty field vector; omitted `∷` leaves `cast: None`. Fields use
    /// `=`, and the cast goes through full type grammar, including qualified paths.
    /// Variant existence, field completeness, and duplicate fields are not checked here.
    pub(super) fn parse_variant_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Finge)?;

        // Qualified variant path: `finge Bonum { … }` or `finge pkg.Bonum { … }`
        // (imported union under an alias). Terminal segment names the variant.
        // The head canonicalizes through the reader pack, so a localized
        // surface (`variant ConversionFault.Failed { … }`) constructs the same
        // prelude-registered union identity as its annotation or pattern path;
        // unmapped heads stay authored (ordinary namespaces).
        let head = self.parse_ident()?;
        let mut variant = vec![self.canonical_type_ident(head)];
        while self.eat(&TokenKind::Dot) {
            variant.push(self.parse_ident()?);
        }

        let fields = if self.check(&TokenKind::LBrace)
            && !self.typed_constructor_brace_barred()
            && !self.empty_brace_starts_loop_body()
        {
            self.advance();
            let mut fields = Vec::new();
            while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
                let field_start = self.current_span();
                if let Some(error) = self.nested_await_refusal() {
                    return Err(error);
                }
                let name = self.parse_ident()?;
                let op = self.expect_field_value_separator()?;
                let (value, via, recovery) = self.parse_field_init_value(op)?;
                let span = field_start.merge(self.previous_span());
                fields.push(VariantFieldInit {
                    name,
                    op,
                    value,
                    via,
                    recovery,
                    span,
                });
                if !self.consume_item_separator(&TokenKind::RBrace, "variant_field_initializers")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBrace, DiagnosticId::VariantFieldsEnd)?;
            fields
        } else {
            Vec::new()
        };

        // The cast is a full type annotation (`'∷' typeAnnotation` per the
        // EBNF), so a qualified type (`∷ pkg.Exitus`) parses through the type
        // grammar rather than a bare identifier.
        let cast = if self.eat_keyword(&TokenKind::Verte) {
            Some(self.parse_type()?)
        } else {
            None
        };

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Variant(VariantExpr {
                variant,
                fields,
                cast,
            }),
            span,
        })
    }

    /// Parse tuple construction `iuncta<A, B> [a, b]`, starting on its keyword.
    ///
    /// Type arguments must be nonempty and use the type parser's label checks.
    /// The value list may be empty; source order is preserved in both vectors.
    /// Their arity/type agreement is not established here. This helper owns both
    /// closing delimiters and propagates malformed-list errors.
    pub(super) fn parse_tuple_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Iuncta)?;

        self.expect_issue(&TokenKind::LtAscii, DiagnosticId::TupleTypeArgumentsStart)?;
        let type_args = self.finish_tuple_type_args_list()?;

        self.expect_issue(&TokenKind::LBracket, DiagnosticId::TupleElementsStart)?;
        let mut elements = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            elements.push(self.parse_expression()?);
            if !self.consume_item_separator(&TokenKind::RBracket, "iuncta_elements")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::TupleElementsEnd)?;

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Tuple(TupleExpr {
                type_args,
                elements,
            }),
            span,
        })
    }

    /// Parse blockless expression-form `ad` with an ASCII route and optional opener.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   adExpr := `ad` asciiLiteral adOpener?
    ///   adOpener := `(` expression `)`
    /// ```
    ///
    /// WHY: `parse_primary` claims `ad` by spelling without consuming it,
    /// so this function consumes the keyword itself. A missing opener is `None`.
    /// A following `{` is rejected, not consumed as part of this expression;
    /// block-bearing `ad` belongs to statement parsing. No route is opened here.
    /// Whether the current token is `aperi` (`open`) followed on the same physical
    /// line by a single-quoted ASCII route literal (or double-quoted string for
    /// diagnostic recovery), leaving `open(...)` calls and bindings untouched.
    pub(super) fn at_open_route_expr(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Aperi)
            && matches!(
                self.peek_at(1).kind,
                TokenKind::AsciiString(_) | TokenKind::String(_)
            )
            && !self.raw_newline_between_words(0, 1)
    }

    /// Detect retired block-bearing `ad 'route' [(opener)] { ... }` at statement start
    /// while letting expression-form `call 'route' [(opener)] [↦ T] [⊥ default]` parse
    /// as an ordinary expression statement.
    pub(crate) fn at_retired_route_block_stmt(&self) -> bool {
        if matches!(self.peek_at(1).kind, TokenKind::String(_)) {
            return true;
        }
        if !matches!(self.peek_at(1).kind, TokenKind::AsciiString(_)) {
            return false;
        }
        if self.peek_at(2).kind == TokenKind::LBrace {
            return true;
        }
        if self.peek_at(2).kind != TokenKind::LParen {
            return false;
        }
        let mut depth = 0usize;
        let mut idx = 2usize;
        loop {
            match self.peek_at(idx).kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return self.peek_at(idx + 1).kind == TokenKind::LBrace;
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            idx += 1;
        }
    }

    pub(super) fn parse_route_expr(&mut self, is_open: bool) -> Result<Expr, ParseError> {
        let start = self.current_span();
        if is_open {
            self.advance();
        } else {
            self.expect_keyword_ident(TokenKind::Ad)?;
        }
        let id = self.next_id();

        let path = match &self.peek().kind {
            TokenKind::AsciiString(s) => {
                let s = *s;
                self.advance();
                s
            }
            _ => {
                return Err(self.expected_expression_error(DiagnosticId::AdAsciiRoute));
            }
        };

        let opener = if self.eat(&TokenKind::LParen) {
            let expr = self.parse_expression()?;
            self.expect_issue(&TokenKind::RParen, DiagnosticId::AdOpenerEnd)?;
            Some(Box::new(expr))
        } else {
            None
        };

        if self.check(&TokenKind::LBrace) {
            return Err(self.invalid_expression_error(DiagnosticId::ExpressionAdBlock));
        }

        let span = start.merge(self.previous_span());
        Ok(Expr {
            id,
            kind: ExprKind::Route(Box::new(RouteExpr {
                is_open,
                path,
                opener,
                span,
            })),
            span,
        })
    }
}
