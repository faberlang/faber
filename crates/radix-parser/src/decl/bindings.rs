//! Declaration parsing: bindings.

use super::*;

impl Parser {
    // VARIABLE DECLARATIONS

    /// Parse `fixum` and `varia` binding declarations.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// var-decl := (`fixum` | `varia`) binding-head initializer?
    /// binding-head := type pattern | array-pattern | object-pattern
    /// initializer := '←' expr | '↤' expr | '↢' expr | '=' expr
    /// ```
    ///
    /// Enter on the declaration word and return a `Var` or `SizeDecl` kind; the caller supplies
    /// the statement wrapper. Simple bindings require a type slot, including `_` for inference.
    /// Destructuring can omit the type because its pattern owns the names and rest element.
    /// The `=` form records a compile-time initializer; semantic analysis evaluates it.
    /// A missing initializer remains `None`, not a synthesized default value.
    ///
    /// `↤` initializers (conversion-directed assignment) are accepted only when
    /// the written type is concrete: the destination type must name a
    /// conversion target before the right side is converted. Inferred-type bindings (`fixum _`,
    /// `sit _`) and untyped destructuring have no concrete destination and are
    /// rejected with a structured diagnostic.
    ///
    /// # Errors
    ///
    /// Returns errors for missing type/name slots, invalid initializers, malformed patterns, and
    /// invalid size declarations. Retired runtime `fixum` forms append diagnostics after consuming
    /// the declaration, as do retired binding-side value markers; `Ok` can therefore be diagnostic-
    /// bearing. The caller owns recovery after a returned error.
    pub(crate) fn parse_var_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        let keyword_span = self.current_span();
        let mutability = if self.eat_keyword_ident(TokenKind::Fixum) {
            AstMutability::Immutable
        } else if self.eat_keyword_ident(TokenKind::Varia) {
            AstMutability::Mutable
        } else {
            return Err(self.expected_issue_with_keywords(
                DiagnosticId::ExpectedMutabilityKeyword,
                self.current_span(),
                &[radix_lexer::KeywordId::Fixum, radix_lexer::KeywordId::Varia],
            ));
        };

        if self.check_keyword_ident(TokenKind::Magnitudo) {
            return self.parse_size_decl(mutability, true, keyword);
        }

        let stmt = self.parse_var_decl_rest(mutability, keyword.clone(), true, false)?;
        // A run-time `fixum` of a simple binding is the retired spelling of
        // typed `sit` (`PARSE010 runtime_const_retired`): `fixum` states a
        // compile-time fact and goes with `=`. The declaration is parsed whole
        // so recovery resumes after it. Destructuring is diagnosed separately because its
        // replacement is a binder declaration, not a typed simple binding.
        if mutability == AstMutability::Immutable
            && let StmtKind::Var(decl) = &stmt
            && !decl.compile_time
            && decl.await_form.is_none_or(|form| {
                matches!(form, AwaitBindingForm::Assignment | AwaitBindingForm::Arrow)
            })
            && matches!(
                decl.binding,
                BindingPattern::Ident(_) | BindingPattern::Wildcard(_)
            )
        {
            let name = match &decl.binding {
                BindingPattern::Ident(ident) => self.interner.resolve(ident.name).to_owned(),
                _ => "_".to_owned(),
            };
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RuntimeConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    keyword_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", name),
            );
        } else if mutability == AstMutability::Immutable
            && let StmtKind::Var(decl) = &stmt
            && !decl.compile_time
            && matches!(
                decl.binding,
                BindingPattern::Array { .. } | BindingPattern::Object { .. }
            )
        {
            // A destructuring head is a binder: it takes `sit`/`varia`.
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::BinderConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    keyword_span,
                )
                .with_arg("keyword", keyword),
            );
        }
        Ok(stmt)
    }

    /// Parse the binding tail after the declaration word has already been consumed.
    ///
    /// `allow_compile_time` makes `=` enter the constant-initializer parser, which still rejects
    /// writable bindings. `recover_ascii_eq` consumes a single `=` as a run-time initializer
    /// instead, so a retired typed `var` keeps its binding and the next statement. A real `mut`
    /// binding leaves that flag clear and still reports E0325. `==` stays on the compile-time
    /// path. `sit` leaves that operator unconsumed. `ty == None` denotes untyped
    /// destructuring; `init == None` denotes an omitted initializer. Await arrows preserve their
    /// authored form separately from mutability, while value-side copy/own markers update the
    /// written type mode only when that mode was absent.
    pub(crate) fn parse_var_decl_rest(
        &mut self,
        mutability: AstMutability,
        keyword: String,
        allow_compile_time: bool,
        recover_ascii_eq: bool,
    ) -> Result<StmtKind, ParseError> {
        let (mut ty, binding) = self.parse_typed_binding(keyword.clone())?;
        if (mutability == AstMutability::Mutable || allow_compile_time)
            && let BindingPattern::NameHole(span) = &binding
        {
            return Err(Self::name_hole_writable_error(*span, &keyword));
        }

        let mut compile_time = false;
        let (init, await_form) = if self.eat(&TokenKind::Assign) {
            // Reuse await-binding lowering for declarations and destructuring.
            // A spaced `await (promise)` is a prefix; an adjacent `await(...)`
            // remains a call to the identifier, and a newline ends the binding.
            if self.nested_await_refusal().is_some()
                || (self.check_keyword_ident(TokenKind::Exspecta)
                    && self.peek_at(1).kind == TokenKind::LParen
                    && self.peek_at(1).span.start > self.peek().span.end
                    && self.operand_starts_same_line())
            {
                self.advance();
                (
                    Some(Box::new(self.parse_await_promise()?)),
                    Some(AwaitBindingForm::Arrow),
                )
            } else {
                // Value-side marker (`mut T b ← copy a`, `mut T b ← own a`): the
                // marker names what happens to the initializer, and the binding
                // gets the exclusive-value type mode. The binding-side spelling
                // (`mut copy T b ← a`) is retired (PARSE010).
                if let Some(slot) = ty.as_mut().filter(|slot| slot.mode.is_none())
                    && let Some(mode) = self.parse_value_marker(None)
                {
                    slot.mode = Some(mode);
                }
                (Some(Box::new(self.parse_expression()?)), None)
            }
        } else if recover_ascii_eq && self.check(&TokenKind::Eq) && !self.eq_ascii_pair() {
            self.advance();
            (Some(Box::new(self.parse_expression()?)), None)
        } else if allow_compile_time && self.check(&TokenKind::Eq) {
            compile_time = true;
            self.parse_compile_time_initializer(mutability, &binding)?
        } else if !allow_compile_time && self.check(&TokenKind::Eq) && !self.eq_ascii_pair() {
            (Some(Box::new(self.parse_ascii_eq_initializer()?)), None)
        } else if self.check(&TokenKind::ConversioAssign)
            || ((!allow_compile_time || mutability == AstMutability::Mutable)
                && self.check(&TokenKind::ConversioShapedAssign))
        {
            (
                Some(Box::new(self.parse_conversion_assign_initializer(
                    ty.as_ref(),
                    &binding,
                )?)),
                None,
            )
        } else if self.eat(&TokenKind::AwaitAssign) {
            if !matches!(
                binding,
                BindingPattern::Ident(_) | BindingPattern::NameHole(_)
            ) {
                return Err(Self::expected_issue_error(
                    DiagnosticId::AwaitBindingRequiresName,
                    self.previous_span(),
                ));
            }
            (
                Some(Box::new(self.parse_expression()?)),
                Some(AwaitBindingForm::Assignment),
            )
        } else {
            (None, None)
        };

        Ok(StmtKind::Var(VarDecl {
            mutability,
            await_form,
            ty,
            binding,
            init,
            compile_time,
        }))
    }

    /// Whether the `ref` word at statement start opens a local declaration:
    /// a type word follows (`ref Node cur ← head`).
    pub(super) fn at_ref_local_decl(&self) -> bool {
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_)
        )
    }

    /// Parse `ref T name ← place` as a writable-name binding with a read-only access type.
    ///
    /// Unlike other binding introducers, `ref` stays under the cursor for `parse_type` to consume
    /// as the access mode. A lone name and `←` initializer are required; missing arrows and
    /// non-name patterns return named errors immediately. A value-side copy/own marker appends
    /// `ref_local_value_marker` but the expression is still parsed for recovery. This routine
    /// records syntax only: whether the initializer is a legal place is a semantic check.
    pub(super) fn parse_ref_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        let keyword_span = self.current_span();
        if self.keyword_ident_at(1) == Some(TokenKind::Magnitudo)
            && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
        {
            return Err(ParseError::from_id(
                DiagnosticId::SizeWitnessRequiresLet,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            ));
        }
        let (ty, binding) = self.parse_typed_binding(keyword.clone())?;
        if !matches!(binding, BindingPattern::Ident(_)) {
            return Err(ParseError::from_id(
                DiagnosticId::RefLocalRequiresName,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword));
        }
        if !self.eat(&TokenKind::Assign) {
            return Err(ParseError::from_id(
                DiagnosticId::RefLocalRequiresInitializer,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword));
        }
        let marker_span = self.current_span();
        let marker = self.current_word();
        if self.parse_value_marker(None).is_some() {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RefLocalValueMarker,
                    ParseErrorKind::DeclarationInvalid,
                    marker_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("marker", marker),
            );
        }
        let init = Box::new(self.parse_expression()?);
        Ok(StmtKind::Var(VarDecl {
            mutability: AstMutability::Mutable,
            await_form: None,
            ty,
            binding,
            init: Some(init),
            compile_time: false,
        }))
    }

    /// Spelling of the identifier word at the cursor (empty for any other
    /// token), as written in the source.
    pub(crate) fn current_word(&self) -> String {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        }
    }

    /// Record the retired binding-side marker (`mut copy T b ← a`,
    /// `mut own T b ← a`): `PARSE010 binding_marker_moved_to_value`, args
    /// `keyword` (the declaration word as written), `marker` (the marker word
    /// as written) and `name`.
    ///
    /// The marker goes on the value (`mut T b ← copy a`). The declaration is still
    /// parsed whole so recovery resumes after it. Parameter markers
    /// (`fn f(copy T p)`) are not affected: only the binding position.
    pub(super) fn record_binding_marker_retired(
        &mut self,
        span: Span,
        keyword: String,
        marker: String,
        binding: &BindingPattern,
    ) {
        let name = match binding {
            BindingPattern::Ident(ident) => self.interner.resolve(ident.name).to_owned(),
            _ => "name".to_owned(),
        };
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::BindingMarkerMovedToValue,
                ParseErrorKind::DeclarationInvalid,
                span,
            )
            .with_arg("keyword", keyword)
            .with_arg("marker", marker)
            .with_arg("name", name),
        );
    }

    /// Parse the optional written type and the binding pattern of a binding
    /// declaration. A retired binding-side `copy`/`own` marker leaves the
    /// declaration parsing whole but is recorded through
    /// `record_binding_marker_retired`. `None` is reserved for bracket/brace destructuring;
    /// `_` instead produces an explicit inferred type. Parsing a lone binding also records its
    /// name for the parser's legacy-null disambiguation, not for semantic name resolution.
    pub(super) fn parse_typed_binding(
        &mut self,
        keyword: String,
    ) -> Result<(Option<TypeExpr>, BindingPattern), ParseError> {
        let marker_span = self.current_span();
        let marker = self.current_word();
        let ty = if self.check(&TokenKind::LBracket) || self.check(&TokenKind::LBrace) {
            None
        } else {
            let first = self.current_span();
            let ty = self.parse_type_before_name()?;
            // `let x: T` writes the name first. Point at the colon and name the
            // type-before-name form instead of the identifier the pattern wanted.
            if let TypeExprKind::Named(_, args) = &ty.kind
                && args.is_empty()
                && self.check(&TokenKind::Colon)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ForeignDeclarationHabit,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            // A lone word read as a type and followed by an initializer
            // operator was the name: the type slot is missing.
            if let TypeExprKind::Named(ident, args) = &ty.kind
                && args.is_empty()
                && matches!(
                    self.peek().kind,
                    TokenKind::Assign
                        | TokenKind::Eq
                        | TokenKind::ConversioAssign
                        | TokenKind::ConversioShapedAssign
                        | TokenKind::AwaitAssign
                )
            {
                let name = self.interner.resolve(ident.name).to_owned();
                return Err(ParseError::from_id(
                    DiagnosticId::BindingTypeSlotRequired,
                    ParseErrorKind::DeclarationInvalid,
                    first,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", name));
            }
            Some(ty)
        };

        let binding = self.parse_binding_pattern()?;
        if ty
            .as_ref()
            .is_some_and(|slot| matches!(slot.mode, Some(TypeMode::Copy | TypeMode::Own)))
        {
            if self.options.edition >= radix_diagnostics::Edition::Hyginus {
                // Hard-removed in hyginus (2.0) per ruling prior work: drop the 1.x
                // `binding_marker_moved_to_value` recognizer and fail as an ordinary
                // type syntax error.
                return Err(ParseError::from_id(
                    DiagnosticId::ExpectedTypeName,
                    ParseErrorKind::TypeInvalid,
                    marker_span,
                ));
            }
            self.record_binding_marker_retired(marker_span, keyword, marker, &binding);
        }

        Ok((ty, binding))
    }

    /// Parse the `= expr` initializer of a local compile-time constant, entering on `=`.
    ///
    /// `=` states a compile-time fact, so only an immutable named binding may
    /// use it: `varia` is a runtime store and destructuring has no single
    /// constant to name. Both return named errors at `=`; no expression is evaluated here.
    pub(super) fn parse_compile_time_initializer(
        &mut self,
        mutability: AstMutability,
        binding: &BindingPattern,
    ) -> Result<(Option<Box<Expr>>, Option<AwaitBindingForm>), ParseError> {
        let span = self.current_span();
        if mutability == AstMutability::Mutable {
            return Err(ParseError::from_id(
                DiagnosticId::MutCompileTimeInitializer,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        if !matches!(binding, BindingPattern::Ident(_)) {
            return Err(ParseError::from_id(
                DiagnosticId::CompileTimeRequiresName,
                ParseErrorKind::DeclarationInvalid,
                span,
            ));
        }
        self.advance();
        Ok((Some(Box::new(self.parse_expression()?)), None))
    }

    /// Whether the current `generis` word opens the retired module-level
    /// static: the next token must begin a type (an identifier or a
    /// parenthesized type). Anything else leaves `generis` an identifier.
    pub(super) fn at_retired_static_decl(&self) -> bool {
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::LParen
        )
    }

    /// Diagnose the retired module-level static: `PARSE010
    /// static_decl_retired`, args `keyword` (the spelling as written, i.e.
    /// the pack's `generis` row) and `name`.
    ///
    /// The old declaration (the genus static-field production) is parsed
    /// whole so recovery resumes after it, then answered as the constant it
    /// became (`fixum T NAME = e`). The returned tree remains diagnostic-bearing and is not
    /// evidence of successful analysis. An initializer marks the recovery binding as compile-time.
    pub(super) fn parse_retired_static_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword_span = self.current_span();
        let keyword = match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        };
        // The keyword is consumed here, so the member-level retirement
        // diagnostic does not stack on the module-level one.
        self.advance();
        let mut field = self.parse_field_decl(false)?;
        // The old surface also took `←` here (a named error then); consume the
        // initializer so the whole declaration is skipped, not half of it.
        if field.init.is_none() && self.eat(&TokenKind::Assign) {
            field.init = Some(Box::new(self.parse_expression()?));
        }
        let name = self.interner.resolve(field.name.name).to_owned();
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::StaticDeclRetired,
                ParseErrorKind::DeclarationInvalid,
                keyword_span,
            )
            .with_arg("keyword", keyword)
            .with_arg("name", name),
        );
        let compile_time = field.init.is_some();
        Ok(StmtKind::Var(VarDecl {
            mutability: AstMutability::Immutable,
            await_form: None,
            ty: Some(field.ty),
            binding: BindingPattern::Ident(field.name),
            init: field.init,
            compile_time,
        }))
    }

    /// Synthesize a concrete, identifier-only destination for `↤` or `↞`.
    /// The shared assignment tail preserves the operator and its clauses.
    pub(super) fn parse_conversion_assign_initializer(
        &mut self,
        ty: Option<&TypeExpr>,
        binding: &BindingPattern,
    ) -> Result<Expr, ParseError> {
        let has_concrete_type = ty.is_some_and(|t| !matches!(t.kind, TypeExprKind::Infer));
        let BindingPattern::Ident(ident) = binding else {
            return Err(self.conversion_assign_requires_concrete_type_error());
        };
        if !has_concrete_type {
            return Err(self.conversion_assign_requires_concrete_type_error());
        }
        // `Ident` is not `Clone`; rebuild the binding name for the target
        // expression from its Copy fields.
        let ident_name = ident.name;
        let ident_span = ident.span;
        let id = self.next_id();
        let target = Expr {
            id,
            kind: ExprKind::Ident(Ident {
                name: ident_name,
                span: ident_span,
            }),
            span: ident_span,
        };
        // A declaration enters the assignment tail without `parse_expression`'s root reset.
        if self.expression_contexts == 0 && self.check(&TokenKind::ConversioShapedAssign) {
            self.folded_operators = 0;
        }
        self.parse_assignment_tail(target, ident_span)
    }

    /// The conversion-assignment destination error shared by declarations whose written type
    /// cannot name a conversion target (inferred types, untyped destructuring, or wildcards).
    pub(super) fn conversion_assign_requires_concrete_type_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ConversionAssignRequiresConcreteType,
            ParseErrorKind::Unexpected,
            self.current_span(),
        )
    }

    /// Parse `exspecta future` — await-discard.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// exspecta-stmt := `exspecta` expr
    /// ```
    ///
    /// The dispatcher supplies the introducer span while the cursor still points to `exspecta`.
    /// The parser requires an expression, not proof that it is a promise or has a compatible
    /// alternate-exit type; those checks belong to semantic analysis.
    pub(super) fn parse_await_discard_stmt(
        &mut self,
        start: radix_lexer::Span,
    ) -> Result<StmtKind, ParseError> {
        self.advance();
        let future = Box::new(self.parse_await_promise()?);
        let span = start.merge(self.previous_span());
        Ok(StmtKind::AwaitDiscard(AwaitDiscardStmt { future, span }))
    }

    /// Parse the size-binding tail after the immutable/writable declaration word.
    ///
    /// Requires `magnitudo`, a name, and an initializer. Writable size bindings fail before the
    /// name is read. `allow_static` keeps `=` exclusive to `const size`; the static path checks
    /// the initializer uses ordinary expression parsing and is checked semantically.
    /// A retired run-time `const size` is consumed whole and diagnosed, including its await form.
    pub(super) fn parse_size_decl(
        &mut self,
        mutability: AstMutability,
        allow_static: bool,
        keyword: String,
    ) -> Result<StmtKind, ParseError> {
        let size_span = self.current_span();
        self.expect_keyword_ident(TokenKind::Magnitudo)?;
        if mutability == AstMutability::Mutable {
            return Err(ParseError::from_id(
                DiagnosticId::SizeIsWriteOnce,
                ParseErrorKind::DeclarationInvalid,
                size_span,
            ));
        }
        let name = if self.check(&TokenKind::Question) && !allow_static {
            let span = self.advance().span;
            Ident {
                name: self.interner.intern("?"),
                span,
            }
        } else {
            self.parse_ident()?
        };
        let is_static = if self.eat(&TokenKind::Eq) {
            if !allow_static {
                return Err(ParseError::from_id(
                    DiagnosticId::SizeStaticRequiresConst,
                    ParseErrorKind::DeclarationInvalid,
                    size_span,
                )
                .with_arg("name", self.interner.resolve(name.name)));
            }
            true
        } else if self.eat(&TokenKind::Assign)
            || (allow_static && self.eat(&TokenKind::AwaitAssign))
        {
            false
        } else if !allow_static {
            return Err(ParseError::from_id(
                DiagnosticId::SizeWitnessRequiresInitializer,
                ParseErrorKind::DeclarationInvalid,
                size_span,
            )
            .with_arg("name", self.interner.resolve(name.name)));
        } else {
            self.expect_issue(&TokenKind::Assign, DiagnosticId::SizeDeclarationAssignment)?;
            false
        };
        let init = Box::new(self.parse_expression()?);
        if allow_static && !is_static {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::RuntimeConstRetired,
                    ParseErrorKind::DeclarationInvalid,
                    size_span,
                )
                .with_arg("keyword", keyword)
                .with_arg("name", self.interner.resolve(name.name)),
            );
        }
        Ok(StmtKind::SizeDecl(radix_syntax::SizeDecl {
            name,
            init,
            is_static,
        }))
    }

    /// Whether the cursor (just after `sit`) starts a written type slot
    /// (`T`, or `_` to infer) before the name. A lone name followed by an
    /// initializer operator, a line break or a block end is the type-omitted
    /// form, which does not exist (`binding_type_slot_required`).
    pub(super) fn at_typed_sit_decl(&self) -> bool {
        if !matches!(self.peek().kind, TokenKind::Ident(_)) {
            return !matches!(self.peek().kind, TokenKind::LBracket | TokenKind::LBrace);
        }
        // A mode word opens a type only when a type word follows it; a
        // binding may still be named like a mode word (`sit copy ← 1`).
        if (self.check_keyword_ident(TokenKind::De)
            || self.check_keyword_ident(TokenKind::Varia)
            || self.check_keyword_ident(TokenKind::Own)
            || self.check_keyword_ident(TokenKind::Copy))
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::LParen
            )
        {
            return true;
        }
        match self.peek_at(1).kind {
            TokenKind::Assign
            | TokenKind::ConversioAssign
            | TokenKind::ConversioShapedAssign
            | TokenKind::AwaitAssign
            | TokenKind::Eq
            | TokenKind::RBrace
            | TokenKind::Eof => false,
            _ => !self.raw_newline_between_words(0, 1),
        }
    }

    /// Whether a raw `Newline` token separates the non-trivia words at
    /// `first` and `second` (lookahead offsets from the cursor).
    pub(crate) fn raw_newline_between_words(&self, first: usize, second: usize) -> bool {
        let base = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let (Some(&a), Some(&b)) = (
            self.non_trivia_indices.get(base + first),
            self.non_trivia_indices.get(base + second),
        ) else {
            return true;
        };
        self.tokens[a..b]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Parse `sit` (en `let`) run-time write-once declarations.
    ///
    /// Every declaration writes its type slot: `sit T name ← e`, or `sit _
    /// name ← e` to ask for inference. The type-omitted shorthand (`sit name ←
    /// e`) does not exist: it is `PARSE010 binding_type_slot_required`
    /// (args `keyword`, `name`).
    pub(super) fn parse_let_decl(&mut self) -> Result<StmtKind, ParseError> {
        let keyword = self.current_word();
        self.expect_keyword_ident(TokenKind::Sit)?;

        // `let mut T name ← v` pairs two binding introducers. Name the pair at
        // the second word and keep the writable reading, so the rest of the
        // declaration still parses instead of the marker landing on the type.
        if self.check_keyword_ident(TokenKind::Varia) {
            let span = self.current_span();
            let pair = format!("{keyword} {}", self.current_word());
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::CombinedBindingIntroducers,
                    ParseErrorKind::DeclarationInvalid,
                    span,
                )
                .with_arg("keyword", pair)
                .with_arg("writable", self.current_word()),
            );
            self.advance();
            return self.parse_var_decl_rest(AstMutability::Mutable, keyword, false, false);
        }

        // Destructuring head: `sit [a, b] ← e` / `sit { a, b } ← e`.
        if self.check(&TokenKind::LBracket) || self.check(&TokenKind::LBrace) {
            return self.parse_var_decl_rest(AstMutability::Immutable, keyword, false, false);
        }

        // An initialized `let size N ← e` is the run-time size witness form.
        // Static `=` belongs only to `const size`; a deferred let receives a
        // named initializer diagnostic rather than falling through as a type.
        if self.check_keyword_ident(TokenKind::Magnitudo)
            && matches!(
                self.peek_at(1).kind,
                TokenKind::Ident(_) | TokenKind::Question
            )
        {
            return self.parse_size_decl(AstMutability::Immutable, false, keyword);
        }

        if self.at_typed_sit_decl() {
            return self.parse_var_decl_rest(AstMutability::Immutable, keyword, false, false);
        }
        Err(self.type_slot_required_error(keyword))
    }

    /// `PARSE010 binding_type_slot_required`: a declaration word followed
    /// directly by a name and no type slot. The word at the cursor is the
    /// would-be name; `_` is the explicit request to infer.
    pub(super) fn type_slot_required_error(&self, keyword: String) -> ParseError {
        ParseError::from_id(
            DiagnosticId::BindingTypeSlotRequired,
            ParseErrorKind::DeclarationInvalid,
            self.current_span(),
        )
        .with_arg("keyword", keyword)
        .with_arg("name", self.current_word())
    }

    /// Parse a declaration or loop binding target at the current token.
    ///
    /// Returns a lone contextual binding name, `?` name hole, array pattern, or object pattern;
    /// an empty array/object is preserved as an empty pattern. Array elements may nest arrays,
    /// while object fields retain optional aliases. A rest name, when present, is final and has
    /// no following comma. `_` is refused as a lone binding or an array-pattern element: it
    /// fills a type slot, never a name slot (operator ruling 2026-11-02); `?` takes its place.
    /// This is distinct from the match-pattern grammar in `pattern.rs`, where `case _` stays
    /// the catch-all. Only the lone-name path calls `note_value_binding`
    /// for legacy-null disambiguation.
    ///
    /// # Errors
    ///
    /// Returns identifier, delimiter, separator, rest-placement, or nesting-budget errors. The
    /// caller must recover; this helper neither synchronizes nor resolves the bound names.
    pub(crate) fn parse_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        if let TokenKind::LBracket = self.peek().kind {
            return self.parse_array_binding_pattern();
        }

        if let TokenKind::LBrace = self.peek().kind {
            return self.parse_object_binding_pattern();
        }

        if matches!(self.peek().kind, TokenKind::Question) {
            let span = self.advance().span;
            return Ok(BindingPattern::NameHole(span));
        }

        if let TokenKind::Underscore(_) = self.peek().kind {
            let span = self.peek().span;
            self.advance();
            return Err(Self::underscore_name_slot_error(span));
        }

        let ident = self.parse_contextual_ident(KeywordOwner::BindingTarget)?;
        self.note_value_binding(&ident);
        Ok(BindingPattern::Ident(ident))
    }

    /// Parse an array binding, charging the nesting budget when an element is another array.
    ///
    /// The outer entry is uncharged here; recursive elements bypass the expression parser and
    /// therefore need their own guard. `is_rest == None` means no remainder binding was written.
    pub(super) fn parse_array_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        let start = self.current_span();
        self.expect_issue(&TokenKind::LBracket, DiagnosticId::ArrayBindingPatternStart)?;

        let mut elements = Vec::new();
        let mut rest = None;

        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Ceteri) {
                rest = Some(self.parse_ident()?);
                if self.check(&TokenKind::Comma) {
                    return Err(self.rest_item_comma_error("array_binding_pattern"));
                }
                break;
            }

            let element = if matches!(self.peek().kind, TokenKind::Question) {
                BindingPattern::NameHole(self.advance().span)
            } else if let TokenKind::Underscore(_) = self.peek().kind {
                let span = self.peek().span;
                self.advance();
                return Err(Self::underscore_name_slot_error(span));
            } else if let TokenKind::LBracket = self.peek().kind {
                // A nested pattern nests one `array_binding_pattern` level and
                // never re-enters the expression grammar, so the depth budget is
                // charged at this recursion.
                let span = self.current_span();
                self.nested(ParseErrorKind::StatementInvalid, span, |parser| {
                    parser.parse_array_binding_pattern()
                })?
            } else {
                BindingPattern::Ident(self.parse_ident()?)
            };

            elements.push(element);

            if !self.consume_item_separator(&TokenKind::RBracket, "array_binding_pattern")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ArrayBindingPatternEnd)?;
        let span = start.merge(self.previous_span());
        Ok(BindingPattern::Array {
            elements,
            is_rest: rest,
            span,
        })
    }

    /// Parse flat named object fields with optional `ut` aliases and a final remainder binding.
    ///
    /// No recursive field patterns are parsed. An absent alias binds the field's own name; an
    /// absent rest name means remaining fields are not bound by this syntax node.
    pub(super) fn parse_object_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        let start = self.current_span();
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::ObjectBindingPatternStart)?;

        let mut fields = Vec::new();
        let mut rest = None;

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Ceteri) {
                rest = Some(self.parse_ident()?);
                if self.check(&TokenKind::Comma) {
                    return Err(self.rest_item_comma_error("object_binding_pattern"));
                }
                break;
            }

            let name = self.parse_ident()?;
            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                Some(self.parse_ident()?)
            } else {
                None
            };
            fields.push(ExtractField { name, alias });

            if !self.consume_item_separator(&TokenKind::RBrace, "object_binding_pattern")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ObjectBindingPatternEnd)?;
        let span = start.merge(self.previous_span());
        Ok(BindingPattern::Object {
            fields,
            is_rest: rest,
            span,
        })
    }

    /// `PARSE010 name_hole_writable_refused`: `?` binds nothing, so a writable
    /// (`mut`) or compile-time (`const`) binding has nothing to write or fold.
    pub(crate) fn name_hole_writable_error(span: Span, keyword: &str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::NameHoleWritableRefused,
            ParseErrorKind::DeclarationInvalid,
            span,
        )
        .with_arg("keyword", keyword)
    }

    /// `PARSE010 underscore_name_slot_retired`: `_` is the type hole and never
    /// stands in for a name (operator ruling 2026-11-02). A positional name
    /// slot that binds nothing takes `?` instead.
    pub(super) fn underscore_name_slot_error(span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::UnderscoreNameSlotRetired,
            ParseErrorKind::DeclarationInvalid,
            span,
        )
    }

    /// Diagnose a comma after a rest element: the rest element is always last,
    /// so a following `ceteri` is a duplicate and anything else is a trailing
    /// comma. `position` names the enclosing list for the trailing-comma
    /// diagnostic.
    pub(super) fn rest_item_comma_error(&mut self, position: &'static str) -> ParseError {
        let comma_span = self.current_span();
        self.advance();
        if self.check_keyword_ident(TokenKind::Ceteri) {
            return ParseError::from_id(
                DiagnosticId::DuplicateRestPattern,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("keyword", "ceteri");
        }
        ParseError::from_id(
            DiagnosticId::ItemListTrailingComma,
            ParseErrorKind::Expected,
            comma_span,
        )
        .with_arg("family", "item_list")
        .with_arg("position", position)
    }
}
