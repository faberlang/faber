//! Declaration parsing: annotations.

use super::*;

impl Parser {
    // ANNOTATIONS

    /// Parse zero or more `@` annotations, preserving their order and source spans.
    ///
    /// Known CLI/package annotations are parsed into structured `AST` variants so
    /// `faber` can build command metadata without reparsing token payloads.
    /// Unknown sugar annotations remain token-backed statements, and unknown braced annotations
    /// remain parsed field records for later consumers. An empty vector means no annotation was
    /// present.
    /// Bare forms needing line termination are checked against raw newlines, not trivia-skipping
    /// peeks. Duplicate kernel markers return errors after the stack is read; other annotation-
    /// family compatibility checks are left to consumers.
    pub(crate) fn parse_annotations(&mut self) -> Result<Vec<Annotation>, ParseError> {
        let mut annotations = Vec::new();

        while self.check(&TokenKind::At) {
            let start = self.current_span();
            self.advance();

            let kind = self.parse_annotation_kind()?;
            let span = start.merge(self.previous_span());

            self.require_newline_after_bare_annotation(&kind)?;
            annotations.push(Annotation { kind, span });
        }

        self.check_kernel_annotation_conflicts(&annotations)?;
        Ok(annotations)
    }

    /// Require a physical newline after forms classified as bare sugar, unless at EOF.
    ///
    /// Trivia-skipping keyword lookahead can already see the declaration on the same line; it
    /// cannot prove the annotation ended. Scan raw trivia so a declaration is not silently taken
    /// as an annotation terminator. Payload/braced forms use their own termination rules.
    pub(super) fn require_newline_after_bare_annotation(
        &mut self,
        kind: &AnnotationKind,
    ) -> Result<(), ParseError> {
        if !self.annotation_is_bare_sugar(kind)
            || self.is_at_end()
            || self.raw_newline_before_next_word()
        {
            return Ok(());
        }
        Err(self
            .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
            .with_arg("context", self.bare_annotation_context(kind)))
    }

    /// Whether this form requires the additional raw-newline check after parsing its payload.
    ///
    /// Empty statement annotations and marker forms do; generic statement annotations with
    /// arguments, braced records, and the listed structured CLI/radix forms do not. This is a
    /// termination classification, not proof that the annotation has no payload: route and kernel
    /// forms also reach it. A structured kernel record is distinguished by its consumed `}`.
    pub(super) fn annotation_is_bare_sugar(&self, kind: &AnnotationKind) -> bool {
        // Any annotation terminated by `}` (`@ publica {}`, `@ conversio {}`, `@ commune {}`,
        // `@ nucleum { … }`) is explicitly delimited and needs no physical newline after it.
        if matches!(
            self.tokens.get(self.pos.saturating_sub(1)).map(|t| &t.kind),
            Some(TokenKind::RBrace)
        ) {
            return false;
        }
        match kind {
            AnnotationKind::Statement(stmt) => stmt.args.is_empty(),
            AnnotationKind::Braced(_)
            | AnnotationKind::Cli(_)
            | AnnotationKind::Command(_)
            | AnnotationKind::Option(_)
            | AnnotationKind::Operand(_)
            | AnnotationKind::RadixTypeDomain(_)
            | AnnotationKind::RadixLane(_)
            | AnnotationKind::FaberDeprecated(_)
            | AnnotationKind::FaberDiagnostic(_)
            | AnnotationKind::FaberKernel(_) => false,
            AnnotationKind::Kernel(_) => true,
            // Markers (`@ publica`, `@ conversion`, …) carry no payload.
            _ => true,
        }
    }

    /// Canonical `@ name` context for the annotation-line diagnostic, using
    /// the same Latin family identity the AST keeps. Only bare-sugar kinds
    /// reach this helper.
    pub(super) fn bare_annotation_context(&self, kind: &AnnotationKind) -> String {
        let name = match kind {
            AnnotationKind::Statement(stmt) => self.interner.resolve(stmt.name.name),
            AnnotationKind::Kernel(_) => AnnotationFamily::Kernel.canonical_name(),
            AnnotationKind::Public => AnnotationFamily::Public.canonical_name(),
            AnnotationKind::Protected => AnnotationFamily::Protected.canonical_name(),
            AnnotationKind::Private => AnnotationFamily::Private.canonical_name(),
            AnnotationKind::Internal => AnnotationFamily::Internal.canonical_name(),
            AnnotationKind::Conversion => AnnotationFamily::Conversion.canonical_name(),
            AnnotationKind::Route(_) => AnnotationFamily::Route.canonical_name(),
            _ => "annotation",
        };
        format!("@ {name}")
    }

    /// Parse the payload of `@ ad '<route>'` after the annotation name.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// adAnnotation := `@` `ad` asciiLiteral NEWLINE (annotation NEWLINE)* functioDecl
    /// ```
    ///
    /// Only exact `AsciiString` routes are accepted: `@ ad sed "…"` returns a named unsupported-
    /// pattern diagnostic. The next non-trivia token must start `functio` or another annotation;
    /// this helper does not follow a remaining stack to validate its eventual declaration.
    /// Top-level placement, handler shape, and reserved-route checks belong to semantic analysis.
    pub(super) fn parse_route_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        if self.next_word_is("sed") {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerPatternRouteDeferred));
        }
        let TokenKind::AsciiString(route) = self.peek().kind else {
            return Err(self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRoute));
        };
        let route_span = self.current_span();
        self.advance();
        self.expect_annotation_end("unexpected token after @ ad")?;
        if !self.check(&TokenKind::At) && self.current_keyword_ident() != Some(TokenKind::Functio) {
            return Err(
                self.invalid_annotation_error(DiagnosticId::AnswerAnnotationRequiresFunction)
            );
        }
        Ok(AnnotationKind::Route(RouteAnnotation {
            route,
            route_span,
            head_form: false,
            external: false,
        }))
    }

    /// Parse a generic annotation record after its normalized family name, entering at `{`.
    ///
    /// Fields stay in source order; duplicates and unknown keys are retained for schema consumers.
    /// A small family/key table selects type syntax before the expression fallback, while
    /// `annotatio.target` has a dedicated representation. Empty records are valid syntax here;
    /// separators and delimiters still use the common strict item-list rules.
    pub(super) fn parse_braced_annotation(
        &mut self,
        name: Ident,
    ) -> Result<AnnotationKind, ParseError> {
        let family = AnnotationFamily::from_symbol(name.name, &self.interner);
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::AnnotationFieldsStart)?;

        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field_start = self.current_span();
            let field_name = self.parse_annotation_field_name(family)?;
            let field_key = AnnotationFieldKey::from_symbol(field_name.name, &self.interner);
            self.expect_issue(&TokenKind::Eq, DiagnosticId::AnnotationFieldValueSeparator)?;

            let value = if family == Some(AnnotationFamily::Annotation)
                && field_key == Some(AnnotationFieldKey::Target)
            {
                self.parse_annotation_target_value()?
            } else if Self::braced_annotation_field_uses_type(family, field_key) {
                AnnotationFieldValue::Type(self.parse_type()?)
            } else {
                if matches!(
                    (family, field_key),
                    (
                        Some(AnnotationFamily::Option | AnnotationFamily::Operand),
                        Some(
                            AnnotationFieldKey::Default
                                | AnnotationFieldKey::Global
                                | AnnotationFieldKey::Rest
                                | AnnotationFieldKey::Description
                                | AnnotationFieldKey::Short
                                | AnnotationFieldKey::Long
                        ),
                    ) | (
                        Some(
                            AnnotationFamily::Cli
                                | AnnotationFamily::Command
                                | AnnotationFamily::Json
                        ),
                        Some(AnnotationFieldKey::Name),
                    ) | (
                        Some(AnnotationFamily::Contract),
                        Some(AnnotationFieldKey::Target),
                    ) | (
                        Some(AnnotationFamily::Unimplemented | AnnotationFamily::Translate),
                        Some(AnnotationFieldKey::Target),
                    ) | (
                        Some(AnnotationFamily::Unimplemented),
                        Some(AnnotationFieldKey::Reason),
                    ) | (
                        Some(AnnotationFamily::Translate),
                        Some(AnnotationFieldKey::Method | AnnotationFieldKey::Template),
                    ) | (
                        Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                        Some(AnnotationFieldKey::Lane),
                    )
                ) {
                    self.seal_annotation_value_word()?;
                }
                let mut expr = self.parse_expression()?;
                if matches!(
                    (family, field_key),
                    (
                        Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                        Some(AnnotationFieldKey::Lane)
                    )
                ) && let ExprKind::Literal(Literal::String(sym)) = &mut expr.kind
                {
                    let source = self.interner.resolve(*sym);
                    if let Some(id) = self.annotation_enum_identity_for_text(
                        source,
                        expr.span,
                        &[
                            radix_lexer::KeywordId::Air,
                            radix_lexer::KeywordId::Mir,
                            radix_lexer::KeywordId::HirDirect,
                        ],
                    )? {
                        *sym = self.interner.intern(id.canonical_key());
                    }
                }
                AnnotationFieldValue::Expr(Box::new(expr))
            };

            let span = field_start.merge(self.previous_span());
            fields.push(AnnotationField {
                name: field_name,
                key: field_key,
                value,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RBrace, "annotation_fields")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::AnnotationFieldsEnd)?;
        Ok(AnnotationKind::Braced(BracedAnnotation {
            name,
            family,
            fields,
        }))
    }

    /// Whether a normalized family/key pair must enter the type grammar instead of expressions.
    /// This table is syntactic routing only, not a complete annotation schema or validity check.
    pub(super) fn braced_annotation_field_uses_type(
        family: Option<AnnotationFamily>,
        field_key: Option<AnnotationFieldKey>,
    ) -> bool {
        matches!(
            (family, field_key),
            (
                Some(AnnotationFamily::Option | AnnotationFamily::Operand),
                Some(AnnotationFieldKey::Type),
            ) | (
                Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                Some(AnnotationFieldKey::Allowed),
            )
        )
    }

    /// Parse `@ annotatio { target = … }` values.
    ///
    /// Bare targets, including keyword `functio`, become unparameterized named-type values;
    /// string-started values are rejected. This gives schema consumers an attachment
    /// target without treating a keyword as an ordinary expression. Unknown target names are
    /// not rejected here; only tokens outside these shapes return `annotatio_unknown_target`.
    ///
    /// The word is locale-sealed: a spelling that resolves to a keyword identity under any
    /// surface (pack claim, registry row, foreign attachment table) but differs from the active
    /// spelling reports `wrong_locale_annotation_field`, while the active `functio`/`field`
    /// spellings intern their canonical identity for the shared decoder.
    pub(super) fn parse_annotation_target_value(
        &mut self,
    ) -> Result<AnnotationFieldValue, ParseError> {
        if self.check_keyword_ident(TokenKind::Functio) {
            let span = self.peek().span;
            self.advance();
            let name = self.keyword_ident_id(radix_lexer::KeywordId::Functio, span);
            return Ok(self.named_type_annotation_value(name));
        }
        if matches!(
            self.peek().kind,
            TokenKind::String(_) | TokenKind::AsciiString(_)
        ) {
            return Err(self.invalid_annotation_error(DiagnosticId::ParseAnnotatioUnknownTarget));
        }
        if matches!(
            self.peek().kind,
            TokenKind::Ident(_) | TokenKind::Underscore(_)
        ) {
            let name = self.parse_ident()?;
            let name = self.sealed_annotation_target_ident(name)?;
            return Ok(self.named_type_annotation_value(name));
        }
        Err(self.invalid_annotation_error(DiagnosticId::ParseAnnotatioUnknownTarget))
    }

    /// Seal one authored `annotatio.target` word against the active reader surface.
    ///
    /// The resolution chain is the pack claim, then the registry spec (an undeclared
    /// Latin spelling under a translated pack), then the foreign attachment-surface table
    /// (an undeclared non-Latin spelling under `la`); a claim that yields no keyword id
    /// falls through to the later stages. A word no stage recognizes stays pass-through for
    /// the later `annotatio_unknown_target` refusal. Only the real attachment targets
    /// `functio`/`field` intern their canonical identity when the authored spelling matches;
    /// every other keyword stays authored so both locales refuse it identically.
    pub(super) fn sealed_annotation_target_ident(
        &mut self,
        name: Ident,
    ) -> Result<Ident, ParseError> {
        let authored = self.interner.resolve(name.name).to_owned();
        let Some(id) = self
            .keyword_claim_id_for_text(&authored)
            .or_else(|| lookup_keyword_spec(&authored).map(|spec| spec.id))
            .or_else(|| lookup_foreign_annotation_surface(&authored))
        else {
            return Ok(name);
        };
        let expected = self.keyword_surface(id);
        if expected != authored {
            return Err(ParseError::from_id(
                DiagnosticId::WrongLocaleAnnotationField,
                ParseErrorKind::AnnotationInvalid,
                name.span,
            )
            .with_arg("field", authored)
            .with_arg("expected", expected));
        }
        if matches!(
            id,
            radix_lexer::KeywordId::Functio | radix_lexer::KeywordId::Field
        ) {
            return Ok(self.keyword_ident_id(id, name.span));
        }
        Ok(name)
    }

    /// Wrap a bare annotation value as a nonnullable named type with no mode or arguments.
    /// The original name span is also the entire type span; no type resolution is implied.
    pub(super) fn named_type_annotation_value(&self, name: Ident) -> AnnotationFieldValue {
        let span = name.span;
        let builtin_head =
            radix_types::BuiltinTypeHead::from_canonical_name(self.interner.resolve(name.name))
                .map(radix_types::BuiltinTypeHead::to_syntax);
        AnnotationFieldValue::Type(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name, Vec::new()),
            builtin_head,
            span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        })
    }

    /// Read the CLI command name as one interned string, rejecting extra same-line arguments.
    pub(super) fn parse_cli_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        let name = self.parse_string()?;
        self.expect_annotation_end("unexpected token after @ cli name")?;
        Ok(AnnotationKind::Cli(CliAnnotation { name }))
    }

    /// Read a subcommand name as one interned string, without constructing command metadata.
    pub(super) fn parse_command_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.seal_annotation_value_word()?;
        let name = self.parse_string()?;
        self.expect_annotation_end("unexpected token after @ imperium name")?;
        Ok(AnnotationKind::Command(CommandAnnotation { name }))
    }

    /// Parse an option binding and recognized modifiers into structured CLI annotation fields.
    ///
    /// Omitted type, names, description, and default remain `None`; `global` defaults to false.
    /// Repeated value modifiers overwrite earlier values here. `is_flag` is derived only from an
    /// explicit plain `bivalens` type, not inferred from a default. The loop admits `typus` even
    /// though that word normally terminates annotation arguments as a declaration introducer,
    /// but only while the word and its type stay on the annotation's own line.
    /// Unrecognized same-line modifiers return `invalid_modifier`; schema policy is deferred.
    pub(super) fn parse_option_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        let binding = self.parse_ident()?;
        let mut ty = None;
        let mut short = None;
        let mut long = None;
        let mut description = None;
        let mut global = false;
        let mut default = None;

        while self.is_annotation_arg() || self.on_line_type_modifier() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Brevis,
                radix_lexer::KeywordId::Longum,
                radix_lexer::KeywordId::Typus,
                radix_lexer::KeywordId::Descriptio,
                radix_lexer::KeywordId::Ubique,
                radix_lexer::KeywordId::Vel,
            ])?;
            if self.eat_annotation_ident(TokenKind::Brevis) {
                self.seal_annotation_value_word()?;
                short = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Longum) {
                self.seal_annotation_value_word()?;
                long = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Typus) {
                // The payload keeps the annotation's line. A line break or EOF before
                // it leaves the modifier without its type name; a declaration or block
                // on the next line is never read as that payload.
                if self.raw_newline_before_next_word() || self.is_at_end() {
                    return Err(Self::expected_issue_error(
                        DiagnosticId::ExpectedIdentifier,
                        self.current_span(),
                    ));
                }
                ty = Some(self.parse_type()?);
            } else if self.eat_annotation_ident(TokenKind::Descriptio) {
                self.seal_annotation_value_word()?;
                description = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Ubique) {
                global = true;
            } else if self.eat_annotation_ident(TokenKind::Vel) {
                default = Some(Box::new(self.parse_annotation_default()?));
            } else {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::InvalidModifier)
                    .with_arg("annotation", AnnotationFamily::Option.canonical_name()));
            }
        }

        let flag = ty
            .as_ref()
            .is_some_and(|ty| self.is_annotation_bool_type(ty));

        Ok(AnnotationKind::Option(OptionAnnotation {
            binding,
            ty,
            short,
            long,
            is_flag: flag,
            description,
            global,
            default,
        }))
    }

    /// Parse an optional rest marker, required type/name, and positional-argument modifiers.
    ///
    /// Omitted description/default remain `None`, and the rest/global flags default to false.
    /// Repeated value modifiers overwrite earlier values; an unrecognized argument returns a
    /// named annotation error. CLI arity/default legality is not established by this syntax tree.
    pub(super) fn parse_operand_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        // A foreign rest marker can also be a user-defined type name. Prefer the
        // ordinary parse, and diagnose the marker only when that parse fails but
        // removing the marker produces a valid operand declaration.
        let Some(foreign) = self
            .seal_annotation_enum_word(&[radix_lexer::KeywordId::Ceteri])
            .err()
        else {
            return self.parse_operand_annotation_body();
        };
        let checkpoint = self.checkpoint();
        let normal = self.parse_operand_annotation_body();
        if normal.is_ok() {
            return normal;
        }
        self.restore(checkpoint);
        self.advance_non_keyword();
        let alternative = self.parse_operand_annotation_body();
        self.restore(checkpoint);
        if alternative.is_ok() {
            return Err(foreign);
        }
        self.parse_operand_annotation_body()
    }

    pub(super) fn parse_operand_annotation_body(&mut self) -> Result<AnnotationKind, ParseError> {
        let rest = self.eat_annotation_ident(TokenKind::Ceteri);
        let ty = self.parse_type()?;
        let binding = self.parse_ident()?;
        let mut description = None;
        let mut global = false;
        let mut default = None;

        while self.is_annotation_arg() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Descriptio,
                radix_lexer::KeywordId::Ubique,
                radix_lexer::KeywordId::Vel,
            ])?;
            if self.eat_annotation_ident(TokenKind::Descriptio) {
                self.seal_annotation_value_word()?;
                description = Some(self.parse_string()?);
            } else if self.eat_annotation_ident(TokenKind::Ubique) {
                global = true;
            } else if self.eat_annotation_ident(TokenKind::Vel) {
                default = Some(Box::new(self.parse_annotation_default()?));
            } else {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::InvalidModifier)
                    .with_arg("annotation", "operandus"));
            }
        }

        Ok(AnnotationKind::Operand(OperandAnnotation {
            is_rest: rest,
            ty,
            binding,
            description,
            global,
            default,
        }))
    }

    /// Parse a named generic type domain with at least one type, without checking those types.
    ///
    /// Types accumulate until the annotation type-start predicate stops; there is no comma-list
    /// loop here. Empty domains and leftover annotation arguments return named annotation errors.
    pub(super) fn parse_radix_type_domain_annotation(
        &mut self,
    ) -> Result<AnnotationKind, ParseError> {
        self.expect_annotation_ident(&TokenKind::Typus, "expected 'typus' after @ faber")?;
        let param = self.parse_ident()?;
        if self.next_word_is(radix_lexer::KeywordId::In.canonical_key()) {
            self.advance_non_keyword();
        } else {
            self.expect_annotation_ident(&TokenKind::In, "expected 'in' in @ faber typus domain")?;
        }

        let mut allowed = Vec::new();
        while self.is_annotation_type_start() {
            allowed.push(self.parse_type()?);
        }

        if allowed.is_empty() {
            return Err(self.invalid_annotation_error(DiagnosticId::ParseEmptyRadixTypeDomain));
        }
        self.expect_annotation_end("unexpected token after @ faber typus domain")?;
        Ok(AnnotationKind::RadixTypeDomain(RadixTypeDomainAnnotation {
            param,
            allowed,
        }))
    }

    /// Parse the localized lane marker and its value, rejecting extra same-line arguments.
    /// The returned lane symbol is not validated against a supported-lane catalog here.
    pub(super) fn parse_radix_lane_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.advance(); // The dispatch already matched the lane keyword identity.
        self.seal_annotation_value_word()?;
        let identity = self.annotation_enum_identity(&[
            radix_lexer::KeywordId::Air,
            radix_lexer::KeywordId::Mir,
            radix_lexer::KeywordId::HirDirect,
        ])?;
        let lane = self.parse_lane_value()?;
        let lane = identity.map_or(lane, |id| self.interner.intern(id.canonical_key()));
        self.expect_annotation_end("unexpected token after @ faber lane value")?;
        Ok(AnnotationKind::RadixLane(RadixLaneAnnotation { lane }))
    }

    /// Return whether the next token claims the given canonical [`radix_lexer::KeywordId`]
    /// through the active reader-surface gate (including tokenless annotation keywords).
    pub(super) fn next_keyword_id_is(&self, expected: radix_lexer::KeywordId) -> bool {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.keyword_claim_id(sym) == Some(expected),
            ref kind => expected.token_kind().as_ref() == Some(kind),
        }
    }

    /// Parse `@ faber deprecated` (`la`: `@ faber obsoletum`) in bare, sugar, or braced form.
    ///
    /// Forms:
    /// - `@ faber deprecated`
    /// - `@ faber deprecated "note"`
    /// - `@ faber deprecated "since" "note"`
    /// - `@ faber deprecated { since = "2.1", note = "...", replace = "...", retired = "hyginus" }`
    ///   (`la`: `ex`, `ratio`, `pro`, `finis`)
    pub(super) fn parse_faber_deprecated_annotation(
        &mut self,
    ) -> Result<AnnotationKind, ParseError> {
        // Consume `deprecated` / `obsoletum`.
        self.advance();

        let mut dep = FaberDeprecatedAnnotation {
            braced: false,
            since: None,
            note: None,
            replace: None,
            retired: None,
            since_span: None,
            note_span: None,
            replace_span: None,
            retired_span: None,
            malformed: None,
        };

        if self.check(&TokenKind::LBrace) {
            dep.braced = true;
            self.expect_issue(&TokenKind::LBrace, DiagnosticId::AnnotationFieldsStart)?;
            let is_latin = self.keyword_surface == KeywordSurfaceMode::RegistryDirect
                || self
                    .reader_keyword_surfaces
                    .get(radix_lexer::KeywordId::Obsoletum.canonical_key())
                    .map(String::as_str)
                    == Some(radix_lexer::KeywordId::Obsoletum.canonical_key());

            while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
                let field_start = self.current_span();
                let key_token = self.advance_non_keyword();
                let key_span = key_token.span;
                let raw_key = match key_token.kind {
                    TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                        self.interner.resolve(sym).to_owned()
                    }
                    TokenKind::Ex => radix_lexer::KeywordId::Ex.canonical_key().to_owned(),
                    _ => {
                        return Err(ParseError::from_id(
                            DiagnosticId::AnnotationFieldName,
                            ParseErrorKind::Expected,
                            key_span,
                        )
                        .with_arg("expected", "identifier"));
                    }
                };
                let foreign_expected = [
                    ("since", radix_lexer::KeywordId::Ex.canonical_key()),
                    ("note", AnnotationFieldKey::Reason.canonical_name()),
                    ("replace", radix_lexer::KeywordId::Pro.canonical_key()),
                    ("retired", radix_lexer::ANNOTATION_FIELD_FINIS),
                ]
                .into_iter()
                .find_map(|(english, latin)| {
                    let (foreign, expected) = if is_latin {
                        (english, latin)
                    } else {
                        (latin, english)
                    };
                    (raw_key == foreign).then_some(expected)
                });
                if let Some(expected) = foreign_expected {
                    return Err(ParseError::from_id(
                        DiagnosticId::WrongLocaleAnnotationField,
                        ParseErrorKind::AnnotationInvalid,
                        key_span,
                    )
                    .with_arg("field", raw_key.as_str())
                    .with_arg("expected", expected));
                }
                // The deprecation slots have family-specific Latin spellings, but
                // other registered record keys must still obey the shared seal.
                let is_local_slot = if is_latin {
                    [
                        radix_lexer::KeywordId::Ex.canonical_key(),
                        AnnotationFieldKey::Reason.canonical_name(),
                        radix_lexer::KeywordId::Pro.canonical_key(),
                        radix_lexer::ANNOTATION_FIELD_FINIS,
                    ]
                    .contains(&raw_key.as_str())
                } else {
                    ["since", "note", "replace", "retired"].contains(&raw_key.as_str())
                };
                if !is_local_slot {
                    let canonical = self
                        .reader_keyword_latin_keys
                        .get(&raw_key)
                        .map_or(raw_key.as_str(), String::as_str);
                    self.seal_annotation_field_word(&raw_key, canonical, key_span)?;
                }
                self.expect_issue(&TokenKind::Eq, DiagnosticId::AnnotationFieldValueSeparator)?;
                self.seal_annotation_value_word()?;
                let value_expr = self.parse_expression()?;
                let value_span = value_expr.span;
                let field_span = field_start.merge(value_span);

                let str_val = match &value_expr.kind {
                    ExprKind::Literal(Literal::String(sym)) => Some(*sym),
                    _ => None,
                };

                let slot = if is_latin {
                    if raw_key == radix_lexer::KeywordId::Ex.canonical_key() {
                        Some("since")
                    } else if raw_key == AnnotationFieldKey::Reason.canonical_name() {
                        Some("note")
                    } else if raw_key == radix_lexer::KeywordId::Pro.canonical_key() {
                        Some("replace")
                    } else if raw_key == radix_lexer::ANNOTATION_FIELD_FINIS {
                        Some("retired")
                    } else {
                        None
                    }
                } else {
                    match raw_key.as_str() {
                        "since" => Some("since"),
                        "note" => Some("note"),
                        "replace" => Some("replace"),
                        "retired" => Some("retired"),
                        _ => None,
                    }
                };

                match slot {
                    None => {
                        if dep.malformed.is_none() {
                            dep.malformed = Some((
                                format!("unknown deprecation field '{raw_key}'"),
                                field_span,
                            ));
                        }
                    }
                    Some(canonical) => match str_val {
                        None => {
                            if dep.malformed.is_none() {
                                dep.malformed = Some((
                                    format!(
                                        "deprecation field '{raw_key}' requires a string literal"
                                    ),
                                    value_span,
                                ));
                            }
                        }
                        Some(sym) => {
                            let (target_val, target_span) = match canonical {
                                "since" => (&mut dep.since, &mut dep.since_span),
                                "note" => (&mut dep.note, &mut dep.note_span),
                                "replace" => (&mut dep.replace, &mut dep.replace_span),
                                _ => (&mut dep.retired, &mut dep.retired_span),
                            };
                            if target_val.is_some() {
                                if dep.malformed.is_none() {
                                    dep.malformed = Some((
                                        format!("duplicate deprecation field '{raw_key}'"),
                                        field_span,
                                    ));
                                }
                            } else {
                                *target_val = Some(sym);
                                *target_span = Some(value_span);
                            }
                        }
                    },
                }

                if !self.consume_item_separator(&TokenKind::RBrace, "annotation_fields")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBrace, DiagnosticId::AnnotationFieldsEnd)?;
            return Ok(AnnotationKind::FaberDeprecated(dep));
        }

        // Bare or sugar form: optional 1 string (`note`) or 2 strings (`since`, `note`) on same line.
        let mut strings: Vec<(radix_lexer::Symbol, Span)> = Vec::new();
        while !self.is_at_end()
            && !self.raw_newline_before_next_word()
            && let TokenKind::String(sym) = self.peek().kind
        {
            let span = self.current_span();
            self.advance_non_keyword();
            strings.push((sym, span));
            if strings.len() >= 2 {
                break;
            }
        }
        match strings.as_slice() {
            [] => {}
            [(note, note_span)] => {
                dep.note = Some(*note);
                dep.note_span = Some(*note_span);
            }
            [(since, since_span), (note, note_span)] => {
                dep.since = Some(*since);
                dep.since_span = Some(*since_span);
                dep.note = Some(*note);
                dep.note_span = Some(*note_span);
            }
            _ => {}
        }
        if !self.raw_newline_before_next_word() {
            self.seal_annotation_value_word()?;
        }
        self.expect_annotation_end("unexpected token after @ faber deprecated")?;
        Ok(AnnotationKind::FaberDeprecated(dep))
    }

    /// Parse `@ faber kernel { suffix = "<ascii>" }` (unlocalized compiler directive).
    pub(super) fn parse_faber_kernel_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        // Consume literal unlocalized `kernel`.
        self.advance_non_keyword();
        let brace_span = self.current_span();
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::AnnotationFieldsStart)?;

        let mut kernel = FaberKernelAnnotation {
            suffix: None,
            suffix_span: None,
            malformed: None,
        };

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field_start = self.current_span();
            let key_token = self.advance_non_keyword();
            let key_span = key_token.span;
            let raw_key = match key_token.kind {
                TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                    self.interner.resolve(sym).to_owned()
                }
                _ => {
                    return Err(ParseError::from_id(
                        DiagnosticId::AnnotationFieldName,
                        ParseErrorKind::Expected,
                        key_span,
                    )
                    .with_arg("expected", "identifier"));
                }
            };

            self.expect_issue(&TokenKind::Eq, DiagnosticId::AnnotationFieldValueSeparator)?;
            let value_expr = self.parse_expression()?;
            let value_span = value_expr.span;
            let field_span = field_start.merge(value_span);

            if raw_key != "suffix" {
                if kernel.malformed.is_none() {
                    kernel.malformed = Some((
                        format!("unknown '@ faber kernel' field '{raw_key}'"),
                        field_span,
                    ));
                }
            } else {
                match &value_expr.kind {
                    ExprKind::Literal(Literal::String(sym)) => {
                        if kernel.suffix.is_some() {
                            if kernel.malformed.is_none() {
                                kernel.malformed = Some((
                                    "duplicate '@ faber kernel' field 'suffix'".to_owned(),
                                    field_span,
                                ));
                            }
                        } else {
                            kernel.suffix = Some(*sym);
                            kernel.suffix_span = Some(value_span);
                        }
                    }
                    _ => {
                        if kernel.malformed.is_none() {
                            kernel.malformed = Some((
                                "'@ faber kernel' field 'suffix' requires a string literal"
                                    .to_owned(),
                                value_span,
                            ));
                        }
                    }
                }
            }

            if !self.consume_item_separator(&TokenKind::RBrace, "annotation_fields")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::AnnotationFieldsEnd)?;
        if kernel.suffix.is_none() && kernel.malformed.is_none() {
            kernel.malformed = Some((
                "expected 'suffix' field in '@ faber kernel { ... }'".to_owned(),
                brace_span,
            ));
        }
        Ok(AnnotationKind::FaberKernel(kernel))
    }

    /// Parse `@ faber allow(...)` / `warn(...)` / `deny(...)` (`la`: `permitte`/`mone`/`nega`).
    pub(super) fn parse_faber_diagnostic_annotation(
        &mut self,
        level: DiagnosticDirectiveLevel,
    ) -> Result<AnnotationKind, ParseError> {
        let directive_span = self.advance().span;
        self.expect_issue(&TokenKind::LParen, DiagnosticId::AnnotationFieldsStart)?;
        let mut targets = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let target = match self.peek().kind {
                TokenKind::String(sym) => {
                    let span = self.advance_non_keyword().span;
                    DiagnosticDirectiveTarget {
                        name: self.interner.resolve(sym).to_owned(),
                        span,
                    }
                }
                TokenKind::Ident(sym) => {
                    let start = self.advance_non_keyword().span;
                    let mut name = self.interner.resolve(sym).to_owned();
                    let mut span = start;
                    while self.eat(&TokenKind::Minus) {
                        if let TokenKind::Ident(seg) = self.peek().kind {
                            let seg_span = self.advance_non_keyword().span;
                            name.push('-');
                            name.push_str(self.interner.resolve(seg));
                            span = span.merge(seg_span);
                        } else {
                            return Err(self
                                .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                                .with_arg("context", "@ faber"));
                        }
                    }
                    DiagnosticDirectiveTarget { name, span }
                }
                _ => {
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                        .with_arg("context", "@ faber"));
                }
            };
            targets.push(target);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_issue(&TokenKind::RParen, DiagnosticId::AnnotationFieldsEnd)?;
        self.expect_annotation_end("unexpected token after @ faber diagnostic directive")?;
        Ok(AnnotationKind::FaberDiagnostic(FaberDiagnosticAnnotation {
            level,
            targets,
            directive_span,
        }))
    }

    /// Parse kernel annotation sugar or its specialized record form into the same typed marker.
    /// Retired fragment spellings are rejected here; ordinary empty records and tiers remain.
    pub(super) fn parse_kernel_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        if self.check(&TokenKind::LBrace) {
            return self.parse_braced_kernel_annotation();
        }

        if self.next_annotation_ident_is(TokenKind::Fragment) {
            return Err(self.retired_kernel_fragment_error(self.current_span()));
        }
        if self.eat_annotation_ident(TokenKind::Lane) {
            return Err(self.removed_kernel_lane_error());
        }
        let tier = self.parse_kernel_tier()?;
        self.expect_annotation_end("unexpected token after @ nucleum")?;
        Ok(AnnotationKind::Kernel(KernelAnnotation {
            tier,
            braced: false,
        }))
    }

    /// Parse the optional tier word after `@ nucleum` (`laxus` / `intutus`,
    /// en `relaxed` / `unsafe`). A second tier word and an unknown word refuse by name.
    pub(super) fn parse_kernel_tier(&mut self) -> Result<KernelTier, ParseError> {
        let mut tier = KernelTier::Default;
        let mut written = false;
        while self.is_annotation_arg() {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Laxus,
                radix_lexer::KeywordId::Intutus,
            ])?;
            let word = self.current_keyword_ident();
            let next = match word {
                Some(TokenKind::Laxus) => KernelTier::Relaxed,
                Some(TokenKind::Intutus) => KernelTier::Unsafe,
                Some(TokenKind::Fragment) => {
                    return Err(self.retired_kernel_fragment_error(self.current_span()));
                }
                _ => {
                    let TokenKind::Ident(symbol) = self.peek().kind else {
                        break;
                    };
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

    /// Resolve a bare directive or quoted finite role only in its owning slot.
    pub(super) fn annotation_enum_identity(
        &self,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<Option<radix_lexer::KeywordId>, ParseError> {
        let sym = match self.peek().kind {
            TokenKind::Ident(sym) | TokenKind::String(sym) => sym,
            _ => return Ok(None),
        };
        self.annotation_enum_identity_for_text(
            self.interner.resolve(sym),
            self.current_span(),
            allowed,
        )
    }

    pub(super) fn annotation_enum_identity_for_text(
        &self,
        source: &str,
        span: Span,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<Option<radix_lexer::KeywordId>, ParseError> {
        let active = allowed
            .iter()
            .copied()
            .find(|id| self.keyword_surface(*id) == source);
        if active.is_some() {
            return Ok(active);
        }
        let foreign = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| allowed.contains(id))
            .or_else(|| {
                radix_lexer::FOREIGN_ANNOTATION_VALUE_SURFACES
                    .iter()
                    .find_map(|&(surface, id)| {
                        (surface == source && allowed.contains(&id)).then_some(id)
                    })
            });
        if let Some(id) = foreign {
            let expected = self.keyword_surface(id);
            if source != expected {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::AnnotationInvalid,
                    span,
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
            return Ok(Some(id));
        }
        Ok(None)
    }

    /// Refuse foreign enum words only in their owning annotation slot.
    pub(super) fn seal_annotation_enum_word(
        &self,
        allowed: &[radix_lexer::KeywordId],
    ) -> Result<(), ParseError> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return Ok(());
        };
        let source = self.interner.resolve(sym);
        if allowed.iter().any(|id| self.keyword_surface(*id) == source) {
            return Ok(());
        }
        let id = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| allowed.contains(id))
            .or_else(|| {
                radix_lexer::FOREIGN_ANNOTATION_VALUE_SURFACES
                    .iter()
                    .find_map(|&(surface, id)| {
                        (surface == source && allowed.contains(&id)).then_some(id)
                    })
            });
        if let Some(id) = id {
            let expected = self.keyword_surface(id);
            if expected != source {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::AnnotationInvalid,
                    self.current_span(),
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Append a diagnostic for each nondefault kernel tier on a caller-identified nonkernel slot.
    ///
    /// Callers exclude ordinary function declarations before calling; this helper does not inspect
    /// the declaration itself or reject default-tier markers. Annotations remain in the tree.
    pub(super) fn check_kernel_tier_target(&mut self, annotations: &[Annotation]) {
        for annotation in annotations {
            if let AnnotationKind::Kernel(nucleum) = &annotation.kind
                && nucleum.tier != KernelTier::Default
            {
                self.errors.push(ParseError::from_id(
                    DiagnosticId::KernelTierNotKernel,
                    ParseErrorKind::AnnotationInvalid,
                    annotation.span,
                ));
            }
        }
    }

    /// Parse a kernel record with the default tier. Empty records remain valid; fragment and
    /// removed-lane fields return their dedicated migration diagnostics.
    pub(super) fn parse_braced_kernel_annotation(&mut self) -> Result<AnnotationKind, ParseError> {
        self.expect_issue(
            &TokenKind::LBrace,
            DiagnosticId::KernelAnnotationFieldsStart,
        )?;

        if !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field_name = self.parse_annotation_field_name(Some(AnnotationFamily::Kernel))?;
            let field_name_str = self.interner.resolve(field_name.name).to_owned();
            if field_name_str == "fragment" {
                return Err(self.retired_kernel_fragment_error(field_name.span));
            }
            self.expect_issue(
                &TokenKind::Eq,
                DiagnosticId::KernelAnnotationFieldValueSeparator,
            )?;
            if field_name_str == "lane" {
                return Err(self.removed_kernel_lane_error());
            }
            return Err(self
                .invalid_annotation_error(DiagnosticId::InvalidKernelField)
                .with_arg("field", field_name_str));
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::KernelAnnotationFieldsEnd)?;
        Ok(AnnotationKind::Kernel(KernelAnnotation {
            tier: KernelTier::Default,
            braced: true,
        }))
    }

    /// Construct the removed kernel-lane-binding diagnostic rather than interpreting the old form.
    ///
    /// Uses the current string token as the removed name when available, otherwise the `id`
    /// placeholder. Consuming the lane marker or field assignment is the caller's responsibility;
    /// this helper neither consumes the value nor records the error.
    pub(super) fn removed_kernel_lane_error(&self) -> ParseError {
        let error = self.invalid_annotation_error(DiagnosticId::KernelLaneRemoved);
        match self.peek().kind {
            TokenKind::String(symbol) | TokenKind::AsciiString(symbol) => {
                error.with_arg("name", self.interner.resolve(symbol).to_owned())
            }
            _ => error.with_arg("name", "id"),
        }
    }

    /// Construct the structured migration diagnostic for every retired user-authored fragment
    /// form. The keyword argument uses the active reader surface and the span marks its token.
    pub(super) fn retired_kernel_fragment_error(&self, span: Span) -> ParseError {
        ParseError::from_id(
            DiagnosticId::KernelFragmentModeRetired,
            ParseErrorKind::AnnotationInvalid,
            span,
        )
        .with_arg(
            "keyword",
            self.keyword_surface(radix_lexer::KeywordId::Fragment),
        )
    }

    /// Reject a second kernel marker in a completed annotation stack.
    ///
    /// Reads the stack without mutation; callers decide how to recover the error.
    pub(super) fn check_kernel_annotation_conflicts(
        &self,
        annotations: &[Annotation],
    ) -> Result<(), ParseError> {
        let mut nucleum_span = None;
        for annotation in annotations {
            if let AnnotationKind::Kernel(_) = &annotation.kind {
                if nucleum_span.is_some() {
                    return Err(ParseError::from_id(
                        DiagnosticId::DuplicateKernel,
                        ParseErrorKind::AnnotationInvalid,
                        annotation.span,
                    ));
                }
                nucleum_span = Some(annotation.span);
            }
        }

        Ok(())
    }

    /// Consume a `String` or `Ident` lane value and return its existing interned symbol.
    ///
    /// No lane-catalog lookup or spelling normalization occurs. Other token kinds, including
    /// `AsciiString`, return `expected_lane_value` after consumption.
    pub(super) fn parse_lane_value(&mut self) -> Result<radix_lexer::Symbol, ParseError> {
        let token = self.advance_non_keyword();
        match &token.kind {
            TokenKind::String(sym) | TokenKind::Ident(sym) => Ok(*sym),
            _ => Err(Self::expected_issue_error(
                DiagnosticId::ExpectedLaneValue,
                token.span,
            )),
        }
    }

    /// Read a record key, canonicalizing claimed pack spellings and preserving unknown names.
    /// Canonical symbols enable family/key routing; the span still identifies the authored key.
    ///
    /// Compiler-owned families (`family.is_some()`) seal their keys: an authored spelling
    /// that resolves to a registered field key but differs from the active surface word is a
    /// wrong-locale key, reported before any family-specific retired or removed-key
    /// diagnostic (wrong-locale wins by design). User-defined contract records keep the
    /// full identifier space, so their declared field names are never locale items.
    pub(super) fn parse_annotation_field_name(
        &mut self,
        family: Option<AnnotationFamily>,
    ) -> Result<Ident, ParseError> {
        let token = self.advance();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                if family.is_none() {
                    return Ok(Ident { name: sym, span });
                }
                // Surface → Latin so braced field keys accept pack spellings
                // (`short` → `brevis`) while the syntax record keeps canonical field names.
                // Declared rows canonicalize; undeclared spellings (including
                // Latin under a non-`la` pack) stay as authored.
                let source = self.interner.resolve(sym);
                let latin = self.keyword_claim_key(sym).unwrap_or(source).to_owned();
                self.seal_annotation_field_word(source, &latin, span)?;
                Ok(self.keyword_ident(&latin, span))
            }
            TokenKind::Ceteri => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Ceteri, span)),
            TokenKind::In => Ok(self.keyword_ident_id(radix_lexer::KeywordId::In, span)),
            _ => Err(ParseError::from_id(
                DiagnosticId::AnnotationFieldName,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("expected", "identifier")),
        }
    }

    /// Refuse registered field spellings from another reader locale.
    pub(super) fn seal_annotation_field_word(
        &self,
        source: &str,
        canonical: &str,
        span: Span,
    ) -> Result<(), ParseError> {
        if let Some(id) = AnnotationFieldKey::from_canonical_name(canonical)
            .and_then(|key| key.keyword_id())
            .or_else(|| lookup_foreign_annotation_field_surface(source))
        {
            let expected = self.keyword_surface(id);
            // Identifier symbols are NFKC-normalized by the lexer; pack spellings
            // retain their original bytes (notably Thai sara am).
            let mut interner = radix_lexer::Interner::new();
            let normalized = interner.intern(&expected);
            if interner.resolve(normalized) != source {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleAnnotationField,
                    ParseErrorKind::AnnotationInvalid,
                    span,
                )
                .with_arg("field", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Read and intern a canonical annotation family name while retaining its source span.
    ///
    /// Claimed reader words map to Latin identities, including the shared-field marker `commune`;
    /// unclaimed extension names stay as authored. Wrong-locale checks must happen before this
    /// conversion because the canonical name alone cannot establish which surface was written.
    pub(super) fn parse_annotation_name(&mut self) -> Result<Ident, ParseError> {
        let token = self.advance();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                // Surface → Latin family identity (`kernel` → `nucleum`). The shared-field
                // family is tokenless in the registry, but still claims pack spellings here;
                // all recognized shared-field spellings must produce one `commune` AST marker.
                let source = self.interner.resolve(sym);
                let latin = match self.keyword_claim_key(sym) {
                    Some("shared") => radix_lexer::KeywordId::Commune.canonical_key().to_owned(),
                    Some(latin) => latin.to_owned(),
                    None => source.to_owned(),
                };
                Ok(self.keyword_ident(&latin, span))
            }
            TokenKind::Publica => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Publica, span)),
            TokenKind::Protecta => {
                Ok(self.keyword_ident_id(radix_lexer::KeywordId::Protecta, span))
            }
            TokenKind::Privata => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Privata, span)),
            TokenKind::Interna => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Interna, span)),
            TokenKind::Futura => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Futura, span)),
            TokenKind::Cursor => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Cursor, span)),
            TokenKind::Tag => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Tag, span)),
            TokenKind::Solum => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Solum, span)),
            TokenKind::Omitte => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Omitte, span)),
            TokenKind::Metior => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Metior, span)),
            TokenKind::Nucleum => Ok(self.keyword_ident_id(radix_lexer::KeywordId::Nucleum, span)),
            TokenKind::Fragment => {
                Ok(self.keyword_ident_id(radix_lexer::KeywordId::Fragment, span))
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::AnnotationName,
                ParseErrorKind::Expected,
                span,
            )),
        }
    }

    /// Consume one matching annotation keyword identity; a mismatch leaves the cursor unchanged.
    pub(super) fn eat_annotation_ident(&mut self, expected: TokenKind) -> bool {
        if self.next_annotation_ident_is(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Compare annotation keyword identities through the active reader-surface gate.
    /// The `In` expectation maps to writable-binding identity `Varia`, as in type access modes.
    pub(super) fn next_annotation_ident_is(&self, expected: TokenKind) -> bool {
        // `expected` is a keyword identity; the current word resolves to its
        // identity through the registry in any reader locale.
        // The `in` word is the writable-binding cell's parameter spelling;
        // identity resolution canonicalizes it to `varia`.
        let expected = if expected == TokenKind::In {
            TokenKind::Varia
        } else {
            expected
        };
        self.current_keyword_ident() == Some(expected)
    }

    /// Check the current word against a literal grammar word (not a registry
    /// keyword). Matches the
    /// claimed Latin key when one exists, otherwise the source spelling. Unlike a keyword claim,
    /// a literal marker keeps the raw-source fallback so extension words need not have pack rows.
    pub(super) fn next_word_is(&self, text: &str) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        let source = self.interner.resolve(sym);
        self.keyword_claim_key(sym).unwrap_or(source) == text
    }

    /// Check the current token's exact raw identifier spelling without locale remapping.
    pub(super) fn next_exact_word_is(&self, text: &str) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(sym) if self.interner.resolve(sym) == text)
    }

    /// Require and consume an annotation keyword, or return an error without advancing.
    /// `message` supplies diagnostic context rather than rendered prose; `expected` is canonical.
    pub(super) fn expect_annotation_ident(
        &mut self,
        expected: &TokenKind,
        message: &str,
    ) -> Result<(), ParseError> {
        if self.next_annotation_ident_is(expected.clone()) {
            self.advance();
            Ok(())
        } else {
            let expected_spelling = keyword_spelling_for_token(expected).unwrap_or("");
            Err(self
                .invalid_annotation_error(DiagnosticId::ExpectedAnnotationIdent)
                .with_arg("expected", expected_spelling)
                .with_arg(
                    "context",
                    message.strip_prefix("expected ").unwrap_or(message),
                ))
        }
    }

    /// Reject an extra argument according to the annotation boundary predicate, without consuming.
    ///
    /// This does not itself require a newline or EOF: a declaration, block, or another annotation
    /// also ends the argument run. Bare-form physical-line enforcement happens separately.
    pub(super) fn expect_annotation_end(&mut self, message: &str) -> Result<(), ParseError> {
        if self.is_annotation_arg() {
            Err(self
                .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                .with_arg(
                    "context",
                    message
                        .strip_prefix("unexpected token after ")
                        .unwrap_or(message),
                ))
        } else {
            Ok(())
        }
    }

    /// Construct an annotation issue at the next non-trivia token without appending or advancing.
    pub(super) fn invalid_annotation_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::AnnotationInvalid, self.current_span())
    }

    /// Seal keyword values in compiler-owned payload slots, without reserving
    /// these spellings in ordinary expressions or extension annotation fields.
    pub(super) fn seal_annotation_value_word(&self) -> Result<(), ParseError> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return Ok(());
        };
        if matches!(
            self.peek_at(1).kind,
            TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::Dot
                | TokenKind::Question
                | TokenKind::Bang
        ) {
            return Ok(());
        }
        let source = self.interner.resolve(sym);
        let claim = self.keyword_claim_key_for_text(source);
        if claim.is_some()
            && !(self.keyword_surface == KeywordSurfaceMode::RegistryDirect
                && claim == Some(source))
        {
            return Ok(());
        }
        let id = radix_lexer::KeywordId::from_canonical_key(source)
            .filter(|id| {
                matches!(
                    id,
                    radix_lexer::KeywordId::Verum
                        | radix_lexer::KeywordId::Falsum
                        | radix_lexer::KeywordId::Nulla
                )
            })
            .or_else(|| {
                lookup_foreign_annotation_value_surface(source).filter(|id| {
                    matches!(
                        id,
                        radix_lexer::KeywordId::Verum
                            | radix_lexer::KeywordId::Falsum
                            | radix_lexer::KeywordId::Nulla
                    )
                })
            });
        if let Some(id) = id {
            let expected = self.keyword_surface(id);
            if source != expected {
                return Err(ParseError::from_id(
                    DiagnosticId::WrongLocaleKeyword,
                    ParseErrorKind::ExpressionInvalid,
                    self.current_span(),
                )
                .with_arg("keyword", source)
                .with_arg("expected", expected));
            }
        }
        Ok(())
    }

    /// Parse a CLI default using the same active-surface literal claims as expressions.
    pub(super) fn parse_annotation_default(&mut self) -> Result<Expr, ParseError> {
        self.seal_annotation_value_word()?;
        if let TokenKind::Ident(sym) = self.peek().kind {
            let canonical = radix_lexer::KeywordId::from_canonical_key(self.interner.resolve(sym));
            let literal = match canonical.filter(|id| self.keyword_claim_id(sym) == Some(*id)) {
                Some(radix_lexer::KeywordId::Verum) => Some(Literal::Bool(true)),
                Some(radix_lexer::KeywordId::Falsum) => Some(Literal::Bool(false)),
                Some(radix_lexer::KeywordId::Nulla) => Some(Literal::Nil),
                _ => None,
            };
            if let Some(literal) = literal {
                let span = self.peek().span;
                self.advance();
                let id = self.next_id();
                return Ok(Expr {
                    id,
                    kind: ExprKind::Literal(literal),
                    span,
                });
            }
        }
        self.parse_expression()
    }

    /// Recognize only a nonnullable `bivalens` name with no access mode or generic arguments.
    /// Type aliases and inferred defaults are deliberately not resolved for CLI flag detection.
    pub(super) fn is_annotation_bool_type(&self, ty: &TypeExpr) -> bool {
        matches!(
            &ty.kind,
            TypeExprKind::Named(_, params)
                if params.is_empty()
                    && !ty.nullable
                    && ty.mode.is_none()
                    && ty.builtin_head == Some(SyntaxBuiltinTypeHead::Boolean)
        )
    }

    /// Whether the next token terminates generic annotation arguments as a declaration/block.
    /// This is a boundary subset, not the complete statement dispatcher or recovery-start set.
    pub(super) fn is_declaration_start_token(&self) -> bool {
        // `typus` ends an annotation and starts a declaration. The annotation
        // modifier key `typus` (`@optio … typus <type>`) is consumed inside
        // `parse_optio_annotation`'s own loop, which extends the generic
        // argument guard with the keyword.
        matches!(self.peek().kind, TokenKind::LBrace)
            || self.check_keyword_ident(TokenKind::Importa)
            || self.check_keyword_ident(TokenKind::Incipit)
            || self.check_keyword_ident(TokenKind::Proba)
            || self.check_keyword_ident(TokenKind::Probandum)
            || self.check_keyword_ident(TokenKind::Discretio)
            || self.check_keyword_ident(TokenKind::Fixum)
            || self.check_keyword_ident(TokenKind::Functio)
            || self.check_keyword_ident(TokenKind::Genus)
            || self.check_keyword_ident(TokenKind::Implendum)
            || self.check_keyword_ident(TokenKind::Ordo)
            || self.check_keyword_ident(TokenKind::Sit)
            || self.check_keyword_ident(TokenKind::Typus)
            || self.check_keyword_ident(TokenKind::Varia)
    }

    /// Whether the `typus` option modifier stands on the annotation's own line.
    ///
    /// The generic argument boundary stops at that word because it normally opens a
    /// declaration, so the option loop admits it only while no raw newline separates the
    /// word from the annotation already read.
    pub(super) fn on_line_type_modifier(&self) -> bool {
        !self.raw_newline_before_next_word() && self.check_keyword_ident(TokenKind::Typus)
    }

    /// Whether the next token may extend an unbraced annotation's same-physical-line argument run.
    ///
    /// Another `@`, a recognized declaration/block start, or a raw newline takes precedence over
    /// the token allowlist. The predicate does not consume trivia or validate the argument payload.
    pub(super) fn is_annotation_arg(&self) -> bool {
        if self.check(&TokenKind::At)
            || self.is_declaration_start_token()
            || self.raw_newline_before_next_word()
        {
            return false;
        }

        matches!(
            self.peek().kind,
            TokenKind::Ident(_)
                | TokenKind::Underscore(_)
                | TokenKind::String(_)
                | TokenKind::Integer(_)
                | TokenKind::BigInteger(_)
                | TokenKind::Infinity
                | TokenKind::FloatText { .. }
                | TokenKind::MathAtom(_)
                | TokenKind::Comma
                | TokenKind::Ceteri
                | TokenKind::De
                | TokenKind::Ex
                | TokenKind::Falsum
                | TokenKind::In
                | TokenKind::LParen
                | TokenKind::RParen
                | TokenKind::Arrow
                | TokenKind::ExitArrow
                | TokenKind::LtAscii
                | TokenKind::GtAscii
                | TokenKind::Colon
                | TokenKind::Dot
                | TokenKind::Eq
                | TokenKind::Assign
                | TokenKind::Nulla
                | TokenKind::Si
                | TokenKind::Vel
                | TokenKind::Verum
        )
    }

    /// Whether a radix domain can continue with a type instead of consuming a declaration keyword.
    ///
    /// Ordinary words, `_`, and `(` may start types; a claimed keyword must belong to a type-name
    /// or constructor context. This lookahead is narrower than the complete type grammar.
    pub(super) fn is_annotation_type_start(&self) -> bool {
        match self.peek().kind {
            TokenKind::Ident(sym) => {
                match self.keyword_claim_key(sym).and_then(lookup_keyword_spec) {
                    // A keyword ends the annotation type list unless it is a
                    // type-position word (`modulus`, `iuncta`). A spelling not
                    // declared in the active surface is an ordinary identifier
                    // and stays a type start.
                    Some(spec) => matches!(
                        spec.scope,
                        KeywordScope::Contextual(owners)
                            if owners.iter().any(|o| matches!(
                                o,
                                KeywordOwner::TypeName | KeywordOwner::Constructor
                            ))
                    ),
                    _ => true,
                }
            }
            _ => matches!(
                self.peek().kind,
                TokenKind::Underscore(_) | TokenKind::LParen
            ),
        }
    }
}
