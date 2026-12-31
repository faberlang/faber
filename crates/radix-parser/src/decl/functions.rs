//! Declaration parsing: functions.

use super::*;

impl Parser {
    // FUNCTION DECLARATIONS

    /// Parse a `functio` head and its shared signature/body tail.
    ///
    /// Consumes the pending `@ nondum` flag before descending into the body, so it cannot make an
    /// inner function body optional. Generic parameters precede the value-parameter parentheses.
    ///
    /// A top-level function or a genus method annotated `@ nondum` may omit the
    /// block: it is present in the interface but unavailable, and any use is
    /// refused by semantic analysis. Library analysis
    /// (`allow_bodyless_functions`) keeps accepting signature-only binding
    /// declarations.
    pub(super) fn parse_func_decl(&mut self) -> Result<StmtKind, ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        self.expect_keyword_ident(TokenKind::Functio)?;

        let (decl, _) = self.parse_func_decl_after_head(nondum_declared, false)?;
        Ok(StmtKind::Func(decl))
    }

    /// Parse a kernel head into a function, its semantic marker, and optional boundary trivia.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// kernel-decl := `nucleum` ident generic-params? `(` params `)`
    ///                func-modifier* kernel-mode? posture? return-clause?
    ///                alternate-exit-clause? block
    /// kernel-mode := `laxus` | `intutus`
    /// ```
    ///
    /// The head claims the reader pack's `nucleum` row (`kernel` in English). It produces the same
    /// function/annotation semantics as the `@ nucleum` form. `kernel_head` separately records the
    /// authored head for presentation; the caller attaches the synthesized annotation to the
    /// enclosing statement or class member, not to `FuncDecl::annotations`.
    ///
    /// A bare head (`bare_head`, no authored annotations above it) also
    /// returns the synthetic boundary newline the annotation path folds into
    /// its statement trivia (the annotation line's own terminator, attached
    /// ahead of the declaration). The Faber emitter strips one trailing boundary terminator when
    /// emitting annotations, so a head must supply the annotation-equivalent trivia shape rather
    /// than let that strip consume an authored newline. A head under an annotation stack or in a
    /// genus member returns `None`: the annotation form records no extra terminator there either.
    pub(super) fn parse_kernel_decl(
        &mut self,
        bare_head: bool,
    ) -> Result<(FuncDecl, Annotation, Option<Trivia>), ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        let head_span = self.current_span();
        self.expect_keyword_ident(TokenKind::Nucleum)?;

        let (decl, mode) = self.parse_func_decl_after_head(nondum_declared, true)?;
        // The synthesized marker covers the head word and, when written, the
        // mode words — the same span shape `@ nucleum laxus` owns.
        let span = mode
            .mode_span
            .map_or(head_span, |mode_span| head_span.merge(mode_span));
        let annotation = Annotation {
            kind: AnnotationKind::Kernel(KernelAnnotation {
                tier: mode.tier,
                braced: false,
            }),
            span,
        };
        let head_newline = bare_head.then_some(Trivia::Newline(Newline { span: head_span }));
        Ok((decl, annotation, head_newline))
    }

    /// Parse the declaration body shared by both heads (`functio` and the
    /// kernel head): name, generic parameters, parameter list, modifiers,
    /// [kernel mode], posture, return clause, alternate exit, block.
    ///
    /// `kernel_head` selects the kernel mode slot between the modifier run and
    /// the posture; the parsed mode is returned so the head can synthesize the
    /// nucleum annotation. A `functio` head leaves the slot unparsed and gets
    /// the default (default tier, no written words) back, unused
    /// by its caller. Missing return/alternate annotations remain `None`; they are not synthesized
    /// `vacuum` types. `body == None` requires the bodyless option or `nondum_declared`.
    /// Function-owned annotations/trivia start empty because enclosing wrappers own them here.
    /// Signature syntax errors and a disallowed missing body propagate to the enclosing parser;
    /// a body can also return successfully with diagnostics from block recovery.
    pub(super) fn parse_func_decl_after_head(
        &mut self,
        nondum_declared: bool,
        kernel_head: bool,
    ) -> Result<(FuncDecl, ParsedKernelMode), ParseError> {
        let mut added = Vec::new();
        let result = self.parse_func_decl_scoped(nondum_declared, kernel_head, &mut added);
        for name in added {
            self.declared_type_names.remove(&name);
        }
        result
    }

    pub(super) fn parse_func_decl_scoped(
        &mut self,
        nondum_declared: bool,
        kernel_head: bool,
        added: &mut Vec<String>,
    ) -> Result<(FuncDecl, ParsedKernelMode), ParseError> {
        let name = self.parse_function_name()?;
        let type_params = self.parse_generic_params_scoped(added, false)?;
        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params = self.parse_param_list()?;
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;

        let arena_rejection = kernel_head.then_some(DiagnosticId::ArenaOnKernelDecl);
        let (modifiers, is_arena) = self.parse_func_modifiers(arena_rejection)?;

        let kernel_mode = if kernel_head {
            self.parse_kernel_mode()?
        } else {
            ParsedKernelMode::default()
        };

        let posture = self.parse_callable_posture()?;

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

        let body = if self.check(&TokenKind::LBrace) || self.check(&TokenKind::Therefore) {
            Some(self.parse_reduce_body()?)
        } else if self.check_keyword_ident(TokenKind::Ergo) {
            let start = self.current_span();
            self.advance();
            let stmt = self.parse_stmt()?;
            let span = start.merge(stmt.span);
            Some(BlockStmt {
                statements: vec![stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span,
            })
        } else if self.options.allow_bodyless_functions || nondum_declared {
            None
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::FunctionBodyAbsent,
                ParseErrorKind::FunctionBodyAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }"));
        };

        Ok((
            FuncDecl {
                name,
                type_params,
                params,
                modifiers,
                posture,
                ret,
                err,
                body,
                annotations: Vec::new(),
                leading_trivia: Vec::new(),
                kernel_head,
                is_arena,
            },
            kernel_mode,
        ))
    }

    /// Parse the optional mode in a kernel head, preserving whether any mode words were written.
    ///
    /// `fragment` remains a recognized keyword only to produce the migration diagnostic.
    /// A second tier word (`duplicate_nucleum_tier`) and a non-tier word
    /// (`unknown_nucleum_tier`) are refused by name.
    pub(super) fn parse_kernel_mode(&mut self) -> Result<ParsedKernelMode, ParseError> {
        let start = self.current_span();
        if self.check_keyword_ident(TokenKind::Fragment) {
            return Err(self.retired_kernel_fragment_error(start));
        }
        let tier = self.parse_kernel_mode_tier()?;
        let mode_span = (tier != KernelTier::Default).then(|| start.merge(self.previous_span()));
        Ok(ParsedKernelMode { tier, mode_span })
    }

    /// Parse tier words in a kernel head; callable-posture words end the mode slot.
    pub(super) fn parse_kernel_mode_tier(&mut self) -> Result<KernelTier, ParseError> {
        let mut tier = KernelTier::Default;
        let mut written = false;
        while let TokenKind::Ident(symbol) = self.peek().kind {
            let next = match self.current_keyword_ident() {
                Some(TokenKind::Laxus) => KernelTier::Relaxed,
                Some(TokenKind::Intutus) => KernelTier::Unsafe,
                Some(TokenKind::Fragment) => {
                    return Err(self.retired_kernel_fragment_error(self.current_span()));
                }
                Some(TokenKind::Fiet | TokenKind::Fiunt | TokenKind::Flumen) => break,
                _ => {
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnknownKernelTier)
                        .with_arg("name", self.interner.resolve(symbol).to_owned()));
                }
            };
            if written {
                return Err(self.invalid_annotation_error(DiagnosticId::DuplicateKernelTier));
            }
            self.advance();
            tier = next;
            written = true;
        }
        Ok(tier)
    }

    /// Whether the current `nucleum` word is claimed as a kernel declaration
    /// head: a declaration-name shape must follow, so an ordinary identifier
    /// use, a `kernel(…)` call, or a member access stays expression material.
    pub(super) fn at_kernel_decl_head(&self) -> bool {
        if self.current_keyword_ident() != Some(TokenKind::Nucleum) {
            return false;
        }
        matches!(
            self.peek_at(1).kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::Tag
        )
    }

    /// Parse a top-level `answer '<route>' (...)` declaration head into a function,
    /// its synthesized `Route` annotation, and optional boundary trivia.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// answer-decl := `responsum` asciiLiteral `(` params `)`
    ///                func-modifier* (`externa`? posture? return-clause?
    ///                alternate-exit-clause? | posture? return-clause?
    ///                alternate-exit-clause? block)
    /// ```
    ///
    /// A Faber-served `answer` declaration requires a body; a host-answered
    /// `answer ... external` declaration forbids a body (`E1958 AnswerExternalHasBody`).
    pub(super) fn parse_answer_decl(
        &mut self,
        bare_head: bool,
    ) -> Result<(FuncDecl, Annotation, Option<Trivia>), ParseError> {
        let nondum_declared = std::mem::take(&mut self.nondum_function_pending);
        let head_span = self.current_span();
        self.advance(); // consume `responsum` / `answer`

        let TokenKind::AsciiString(route) = self.peek().kind else {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRoute));
        };
        let route_span = self.current_span();
        self.advance();

        let ordinal = self.next_answer_decl_ordinal;
        self.next_answer_decl_ordinal = ordinal.saturating_add(1);
        let synth_name = self.interner.intern(&format!("__answer_{ordinal}"));
        let name = Ident {
            name: synth_name,
            span: route_span,
        };

        self.expect_issue(
            &TokenKind::LParen,
            DiagnosticId::FunctionDeclarationParametersStart,
        )?;
        let params = self.parse_param_list()?;
        self.expect_issue(
            &TokenKind::RParen,
            DiagnosticId::FunctionDeclarationParametersEnd,
        )?;

        let (modifiers, _is_arena) =
            self.parse_func_modifiers(Some(DiagnosticId::ArenaOnAnswerDecl))?;
        let external_span = if self.eat_identifier_text(radix_lexer::KeywordId::Externa) {
            Some(self.previous_span())
        } else {
            None
        };
        let external = external_span.is_some();

        let posture = self.parse_callable_posture()?;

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

        let body = if self.check(&TokenKind::LBrace)
            || self.check(&TokenKind::Therefore)
            || self.check_keyword_ident(TokenKind::Ergo)
        {
            if external {
                return Err(ParseError::from_id(
                    DiagnosticId::AnswerExternalHasBody,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            if self.check(&TokenKind::LBrace) || self.check(&TokenKind::Therefore) {
                Some(self.parse_reduce_body()?)
            } else {
                let start = self.current_span();
                self.advance();
                let stmt = self.parse_stmt()?;
                let span = start.merge(stmt.span);
                Some(BlockStmt {
                    statements: vec![stmt],
                    end_trivia: Vec::new(),
                    opener_comment: None,
                    span,
                })
            }
        } else if external || self.options.allow_bodyless_functions || nondum_declared {
            None
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::FunctionBodyAbsent,
                ParseErrorKind::FunctionBodyAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }"));
        };

        let span =
            external_span.map_or_else(|| head_span.merge(route_span), |ext| head_span.merge(ext));
        let annotation = Annotation {
            kind: AnnotationKind::Route(RouteAnnotation {
                route,
                route_span,
                head_form: true,
                external,
            }),
            span,
        };
        let func = FuncDecl {
            name,
            type_params: Vec::new(),
            params,
            modifiers,
            posture,
            ret,
            err,
            body,
            annotations: Vec::new(),
            leading_trivia: Vec::new(),
            kernel_head: false,
            is_arena: false,
        };
        let head_newline = bare_head.then_some(Trivia::Newline(Newline { span: head_span }));
        Ok((func, annotation, head_newline))
    }

    /// Whether the current `responsum` word is claimed as an answer declaration
    /// head: a single-quoted ASCII route literal must immediately follow on the
    /// same physical line, so ordinary `answer` bindings and calls stay
    /// expression material.
    pub(super) fn at_answer_decl_head(&self) -> bool {
        self.at_answer_decl_head_at(0)
    }

    pub(super) fn at_answer_decl_head_at(&self, offset: usize) -> bool {
        let TokenKind::Ident(sym) = self.peek_at(offset).kind else {
            return false;
        };
        if self.keyword_claim_id(sym) != Some(radix_lexer::KeywordId::Responsum) {
            return false;
        }
        matches!(self.peek_at(offset + 1).kind, TokenKind::AsciiString(_))
            && !self.raw_newline_between_words(offset, offset + 1)
    }

    /// Fold a declaration head's synthesized marker (`kernel` or `answer`) into
    /// the same declaration's authored annotation stack.
    pub(super) fn merge_head_annotation(
        &mut self,
        mut annotations: Vec<Annotation>,
        head: Annotation,
    ) -> Vec<Annotation> {
        if matches!(head.kind, AnnotationKind::Kernel(_))
            && annotations
                .iter()
                .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)))
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::KernelDoubleHead,
                ParseErrorKind::AnnotationInvalid,
                head.span,
            ));
        }
        annotations.insert(0, head);
        annotations
    }

    /// Fold a kernel head's synthesized marker into the same declaration's authored stack.
    ///
    /// Both heads on one declaration are refused by name — no silent merge.
    /// The synthesized marker
    /// takes the front of the stack, the canonical position the annotation
    /// form writes it in, so both spellings lower to one annotation sequence. Conflicts append
    /// diagnostics but still return the combined stack; callers must not treat that as validation.
    pub(super) fn merge_kernel_head_annotation(
        &mut self,
        mut annotations: Vec<Annotation>,
        head: Annotation,
    ) -> Vec<Annotation> {
        if annotations
            .iter()
            .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)))
        {
            self.errors.push(ParseError::from_id(
                DiagnosticId::KernelDoubleHead,
                ParseErrorKind::AnnotationInvalid,
                head.span,
            ));
        }
        annotations.insert(0, head);
        annotations
    }

    /// Whether `annotation` is the `@ nondum` availability marker, in either
    /// its sugar (`@ nondum [target] ["reason"]`) or braced spelling.
    pub(super) fn is_unimplemented_annotation(&self, annotation: &Annotation) -> bool {
        match &annotation.kind {
            AnnotationKind::Statement(stmt) => {
                radix_syntax::nondum_from_stmt(stmt, &self.interner).is_some()
            }
            AnnotationKind::Braced(braced) => {
                radix_syntax::braced_nondum_view(braced, &self.interner).is_some()
            }
            _ => false,
        }
    }

    /// Parse the optional callable-posture words after modifiers.
    ///
    /// Bare signatures remain synchronous finite. The morphology words are
    /// contextual identifiers, so they are consumed only in this signature slot.
    /// `flumen` denotes the asynchronous stream posture.
    pub(super) fn parse_callable_posture(&mut self) -> Result<CallablePosture, ParseError> {
        if self.english_retired_syntax_hints && self.current_word() == "async_generator" {
            return Err(ParseError::from_id(
                DiagnosticId::AsyncGeneratorRetired,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            )
            .with_arg("keyword", "async_generator"));
        }
        let posture_word = self.current_ident_source();
        if self.eat_identifier_text(radix_lexer::KeywordId::Fiet) {
            if self.check_keyword_ident(TokenKind::Fiunt) {
                let keyword = format!("{} {}", posture_word, self.current_ident_source());
                return Err(ParseError::from_id(
                    DiagnosticId::AsyncGeneratorRetired,
                    ParseErrorKind::DeclarationInvalid,
                    self.previous_span().merge(self.current_span()),
                )
                .with_arg("keyword", keyword));
            }
            Ok(CallablePosture::AsyncFinite)
        } else if self.eat_identifier_text(radix_lexer::KeywordId::Fiunt) {
            if self.check_keyword_ident(TokenKind::Fiet) {
                return Err(ParseError::from_id(
                    DiagnosticId::CallablePostureOrderReversed,
                    ParseErrorKind::DeclarationInvalid,
                    self.current_span(),
                ));
            }
            Ok(CallablePosture::SyncStream)
        } else if self.eat_identifier_text(radix_lexer::KeywordId::Flumen) {
            Ok(CallablePosture::AsyncStream)
        } else {
            Ok(CallablePosture::SyncFinite)
        }
    }

    /// Parse value parameters inside `(...)`.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// param-list := (regular-param (',' regular-param)*)?
    /// regular-param := `ceteri`? axis-marker? type ident (`ut` ident)? (`vel` expr)?
    /// ```
    ///
    /// Enter after `(` and leave `)` unconsumed. An empty vector denotes no value parameters;
    /// generic parameters belong to the earlier angle-bracket list. Alias/default `None` values
    /// mean those clauses were omitted. The axis marker selects `AstParamMode::Axis`; access
    /// modes such as `de` stay on the type rather than changing the default `Owned` parameter mode.
    /// Names and aliases feed legacy-null disambiguation. Commas are required between entries and
    /// forbidden before `)`; this loop does not check name uniqueness or rest/default ordering.
    pub(super) fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        let mut params = Vec::new();

        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let start = self.current_span();

            let rest = self.eat_keyword_ident(TokenKind::Ceteri);
            let axis = self.parse_axis_marker();
            let parsed_ty = self.parse_type_before_name()?;

            let (ty, name) = if self.check(&TokenKind::Colon) {
                self.recover_colon_typed_binding(parsed_ty)?
            } else if self.check(&TokenKind::Question) {
                let span = self.advance().span;
                (
                    parsed_ty,
                    Ident {
                        name: self.interner.intern("?"),
                        span,
                    },
                )
            } else {
                (parsed_ty, self.parse_param_name()?)
            };
            self.note_value_binding(&name);

            // A post-name `sponte` on a parameter is the retired spelling of a
            // nullable type with a `vel` default (`E1889 optional_parameter_retired`).
            // The marker is consumed so recovery resumes at `ut` / `vel`, and the
            // parameter is parsed as if it were not marked.
            let sponte = if self.check_keyword_ident(TokenKind::Sponte) {
                let keyword = self.current_word();
                let marker_span = self.current_span();
                self.advance();
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::OptionalParameterRetired,
                        ParseErrorKind::DeclarationInvalid,
                        marker_span,
                    )
                    .with_arg("keyword", keyword),
                );
                false
            } else {
                false
            };

            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                let alias = self.parse_param_name()?;
                self.note_value_binding(&alias);
                Some(alias)
            } else {
                None
            };

            let default = if self.eat_keyword_ident(TokenKind::Vel) {
                Some(Box::new(self.parse_expression()?))
            } else {
                None
            };

            if self.interner.resolve(name.name) == "?" && (ty.mode.is_some() || alias.is_some()) {
                self.errors.push(Self::expected_issue_error(
                    DiagnosticId::ExpectedIdentifier,
                    name.span,
                ));
            }

            let span = start.merge(self.previous_span());
            params.push(Param {
                sponte,
                mode: if axis {
                    AstParamMode::Axis
                } else {
                    AstParamMode::Owned
                },
                is_rest: rest,
                ty,
                name,
                alias,
                default,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RParen, "function_parameters")? {
                break;
            }
        }

        Ok(params)
    }

    /// Diagnose a mainstream `name: Type` binding and recover `(Type, name)` so the
    /// enclosing parameter list or class body continues parsing without cascading errors.
    pub(super) fn recover_colon_typed_binding(
        &mut self,
        parsed_ty: TypeExpr,
    ) -> Result<(TypeExpr, Ident), ParseError> {
        let colon_span = self.advance().span;
        self.errors.push(ParseError::from_id(
            DiagnosticId::ParameterNameColonType,
            ParseErrorKind::DeclarationInvalid,
            parsed_ty.span.merge(colon_span),
        ));
        let mut actual_ty = self.parse_type()?;
        if actual_ty.mode.is_none() {
            actual_ty.mode = parsed_ty.mode;
        }
        let name = match parsed_ty.kind {
            TypeExprKind::Named(ident, args) if args.is_empty() => ident,
            _ => Ident {
                name: self.interner.intern("_"),
                span: parsed_ty.span,
            },
        };
        Ok((actual_ty, name))
    }

    /// Collect recognized trailing function modifiers in source order, leaving the next token.
    ///
    /// Returns an empty vector when absent and preserves repeats for later validation. Numeric
    /// `exitus` values must fit `i64`; a nonnumeric value is parsed as a name. Removed allocator
    /// modifiers return their targeted diagnostic rather than becoming unrecognized signature text.
    /// When `arena_rejection` is `Some`, contextual `arena` fails immediately with that diagnostic;
    /// otherwise it sets the returned `is_arena` flag and rejects duplicates.
    pub(super) fn parse_func_modifiers(
        &mut self,
        arena_rejection: Option<DiagnosticId>,
    ) -> Result<(Vec<FuncModifier>, bool), ParseError> {
        let mut modifiers = Vec::new();
        let mut is_arena = false;

        loop {
            if self.eat_keyword_ident(TokenKind::Argumenta) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Arguments(name));
            } else if self.at_retired_curata_modifier() {
                return Err(self.allocator_surface_removed_error(crate::stmt::RETIRED_CURATA));
            } else if self.eat_keyword_ident(TokenKind::Errata) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Errors(name));
            } else if self.eat_keyword_ident(TokenKind::Exitus) {
                let value = if let TokenKind::Integer(n) = self.peek().kind {
                    self.advance();
                    match i64::try_from(n) {
                        Ok(n) => ExitValue::Number(n),
                        Err(_) => {
                            return Err(ParseError::from_id(
                                DiagnosticId::ExitValueOutOfRange,
                                ParseErrorKind::Unexpected,
                                self.previous_span(),
                            ));
                        }
                    }
                } else {
                    ExitValue::Name(self.parse_ident()?)
                };
                modifiers.push(FuncModifier::Exit(value));
            } else if self.eat_keyword_ident(TokenKind::Immutata) {
                modifiers.push(FuncModifier::Unchanged);
            } else if self.eat_keyword_ident(TokenKind::Iacit) {
                modifiers.push(FuncModifier::Throws);
            } else if self.eat_keyword_ident(TokenKind::Captura) {
                return Err(ParseError::from_id(
                    DiagnosticId::CaptureOnFunctionDecl,
                    ParseErrorKind::Expected,
                    self.previous_span(),
                ));
            } else if let Some((word, span)) = self.eat_retired_liber_modifier() {
                return Err(Self::retired_liber_modifier_error(word, span));
            } else if self.eat_keyword_ident(TokenKind::Optiones) {
                let name = self.parse_ident()?;
                modifiers.push(FuncModifier::Options(name));
            } else if self.eat_keyword_ident(TokenKind::Purus) {
                modifiers.push(FuncModifier::Pure);
            } else if self.eat_keyword_ident(TokenKind::Generis) {
                if modifiers
                    .iter()
                    .any(|modifier| matches!(modifier, FuncModifier::Static))
                {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                modifiers.push(FuncModifier::Static);
            } else if self.eat_identifier_text(radix_lexer::KeywordId::Arena) {
                if let Some(rejection) = arena_rejection {
                    return Err(ParseError::from_id(
                        rejection,
                        ParseErrorKind::DeclarationInvalid,
                        self.previous_span(),
                    ));
                }
                if is_arena {
                    return Err(ParseError::from_id(
                        DiagnosticId::ModifierDuplicate,
                        ParseErrorKind::ModifierDuplicate,
                        self.previous_span(),
                    ));
                }
                is_arena = true;
            } else {
                break;
            }
        }

        Ok((modifiers, is_arena))
    }

    /// Parse the optional post-name `sponte` marker shared by parameters and fields.
    pub(super) fn parse_post_name_marker(&mut self) -> bool {
        self.eat_keyword_ident(TokenKind::Sponte)
    }
}
