//! Declaration parsing: imports.

use super::*;

impl Parser {
    // IMPORT DECLARATIONS

    /// Parse a source import declaration.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// import-decl := `importa` (`ex` string `publica`? import-kind? | import-record)
    /// import-kind := `sit` ident | `sit` `{` import-value-binding (`,` ...)* `}`
    ///              | ident (`ut` ident)? | '*' `ut` ident
    ///              | `fixum` import-value-binding (`,` import-value-binding)* `,`?
    /// import-value-binding := ident (`ut` ident)?
    /// ```
    ///
    /// The parser only records the import specifier, visibility, binding
    /// shape, and authored clause, plus an optional validated target word.
    /// After `importa`, untargeted `{ ... }` uses the record form; all other
    /// forms use the source-string tail. Both produce one `ImportDecl`, with
    /// private visibility when omitted and source-order selective bindings. The
    /// `sit` shapes are canonical; the unmarked name, `* ut`, and `fixum` tails
    /// stay accepted for one migration window and are marked retired in
    /// `ImportClause` so lowering can warn. Target `None` denotes a normal
    /// Faber import, not a target awaiting inference. Package/library resolution
    /// later interprets the path; this routine does not load it or test target
    /// availability.
    pub(super) fn parse_import_decl(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Importa)?;

        let target = self.parse_import_target()?;
        let (path, visibility, kind, clause) = if target.is_none() && self.check(&TokenKind::LBrace)
        {
            self.parse_import_record()?
        } else {
            self.parse_import_sugar(target.is_some())?
        };

        let span = start.merge(self.previous_span());
        Ok(StmtKind::Import(ImportDecl {
            path,
            visibility,
            kind,
            clause,
            target,
            span,
        }))
    }

    /// Whether lookahead `offset` starts a target-import slot: a plain word (not an active reader
    /// keyword) directly followed by the specifier string,
    /// where `from` / `{` would otherwise stand (`import python "math" m`).
    pub(super) fn at_import_target_slot(&self, offset: usize) -> bool {
        matches!(self.peek_at(offset).kind, TokenKind::Ident(_))
            && self.keyword_ident_at(offset).is_none()
            && matches!(self.peek_at(offset + 1).kind, TokenKind::String(_))
    }

    /// Parse the optional target word of a target-native import.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// target-import := `importa` target string `publica`? import-kind
    /// ```
    ///
    /// The target word is a target CLI name, contextual in this slot only and
    /// never translated. A word that names no target is `PARSE050
    /// import_target_unknown` with a did-you-mean over the target names. `None` means the slot was
    /// not present and consumes nothing; `Some` retains the authored name and span. Recognizing a
    /// target does not establish that a backend is compiled in or supports this import.
    pub(super) fn parse_import_target(&mut self) -> Result<Option<Ident>, ParseError> {
        if !self.at_import_target_slot(0) {
            return Ok(None);
        }
        let word = self.parse_ident()?;
        let spelled = self.interner.resolve(word.name).to_owned();
        if radix_target::Target::from_import_word(&spelled).is_none() {
            let mut error =
                Self::invalid_import_error_at(DiagnosticId::ImportTargetUnknown, word.span)
                    .with_arg("target", spelled.clone());
            if let Some(near) = radix_target::Target::nearest_import_word(&spelled) {
                error = error.with_arg("suggestion", near);
            }
            return Err(error);
        }
        Ok(Some(word))
    }

    /// Parse an import tail, retaining its authored binding clause. Untargeted
    /// tails start with `ex` and may infer the binding; targeted tails require one.
    /// `sit` marks a named or braced binding. Bare and `fixum` tails are legacy.
    /// A private same-line `sit fixum` at EOF is an incomplete legacy selector:
    /// leave `fixum` for the list parser to diagnose the missing member.
    pub(super) fn parse_import_sugar(
        &mut self,
        targeted: bool,
    ) -> Result<(radix_lexer::Symbol, Visibility, ImportKind, ImportClause), ParseError> {
        if !targeted {
            self.expect_keyword_ident(TokenKind::Ex)?;
        }

        let path = self.parse_string()?;
        let path_span = self.previous_span();
        if self.interner.resolve(path).is_empty() {
            return Err(Self::invalid_import_error_at(
                DiagnosticId::ImportNameInferenceFailed,
                path_span,
            ));
        }

        if self.check_keyword_ident(TokenKind::Privata) {
            return Err(Self::removed_import_visibility_error(self.current_span()));
        }
        let explicit_visibility = self.check_keyword_ident(TokenKind::Publica);
        let visibility = if self.eat_keyword_ident(TokenKind::Publica) {
            Visibility::Public
        } else {
            Visibility::Private
        };

        if !targeted
            && !explicit_visibility
            && self.check_keyword_ident(TokenKind::Sit)
            && self.keyword_ident_at(1) == Some(TokenKind::Fixum)
            && self.peek_at(2).kind == TokenKind::Eof
            && !self.raw_newline_between_words(0, 1)
        {
            self.advance();
        }

        let (kind, clause) =
            if self.check_keyword_ident(TokenKind::Sit) && self.import_let_starts_binding() {
                self.eat_keyword_ident(TokenKind::Sit);
                if self.eat(&TokenKind::LBrace) {
                    (
                        ImportKind::Selective {
                            members: self.parse_braced_selective_import_members()?,
                        },
                        ImportClause::Bind,
                    )
                } else {
                    let name = self.parse_decl_name()?;
                    if self.check(&TokenKind::Comma) {
                        return Err(self.import_selective_braces_error());
                    }
                    (
                        ImportKind::Named {
                            name,
                            alias: None,
                            inferred: false,
                        },
                        ImportClause::Bind,
                    )
                }
            } else if !self.raw_newline_before_next_word() && self.check(&TokenKind::LBrace) {
                return Err(self.import_selective_braces_error());
            } else if self.eat(&TokenKind::Star) {
                self.expect_keyword_ident(TokenKind::Ut)?;
                let alias = self.parse_ident()?;
                (ImportKind::Wildcard { alias }, ImportClause::Wildcard)
            } else if self.check_keyword_ident(TokenKind::Fixum)
                && self.import_const_starts_selective_list()
            {
                self.eat_keyword_ident(TokenKind::Fixum);
                (
                    ImportKind::Selective {
                        members: self.parse_selective_import_members()?,
                    },
                    ImportClause::Const,
                )
            } else if Self::is_import_binding_name(&self.peek().kind)
                && !self.at_following_import_decl()
                // An entry keyword opens the following statement; `main async` and `main args x`
                // must not read `main` as the binding because a posture or clause word follows.
                && !matches!(self.keyword_ident_at(0), Some(TokenKind::Incipit))
                && !self.at_declaration_head()
                && (explicit_visibility || !self.import_binding_continues_expression())
                && (explicit_visibility || !matches!(self.peek().kind, TokenKind::Tag))
            {
                let name = self.parse_decl_name()?;
                let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                    Some(self.parse_ident()?)
                } else {
                    None
                };
                (
                    ImportKind::Named {
                        name,
                        alias,
                        inferred: false,
                    },
                    ImportClause::Bare,
                )
            } else if targeted {
                // A target specifier is the target's own module name; Faber never
                // infers a binding from it.
                return Err(Self::invalid_import_error_at(
                    DiagnosticId::ImportTargetBindingRequired,
                    self.current_span(),
                ));
            } else {
                let name = self.infer_import_name(path, path_span)?;
                (
                    ImportKind::Named {
                        name,
                        alias: None,
                        inferred: true,
                    },
                    ImportClause::Omitted,
                )
            };

        Ok((path, visibility, kind, clause))
    }

    /// Parse an untargeted braced import record into the same path/visibility/kind as sugar.
    ///
    /// A source field is required; omitted visibility is private and an omitted name is inferred
    /// from the source. A wildcard alias excludes named/alias fields. Field spellings are
    /// reader-surface identities; unknown/repeated fields and trailing commas fail rather than
    /// silently accepting a last-wins record. Selective imports have no record representation here.
    /// The authored clause is always the record form, never a retired sugar tail.
    pub(super) fn parse_import_record(
        &mut self,
    ) -> Result<(radix_lexer::Symbol, Visibility, ImportKind, ImportClause), ParseError> {
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::ImportRecordStart)?;

        let mut path = None;
        let mut path_span = None;
        let mut visibility = Visibility::Private;
        let mut name = None;
        let mut alias = None;
        let mut wildcard_alias = None;
        let mut seen_fields = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let field = self.parse_import_field_name()?;
            let field_name = self.interner.resolve(field.name).to_owned();
            self.expect_issue(&TokenKind::Eq, DiagnosticId::ImportFieldValueSeparator)?;

            // WHY: unknown names error below on first sight, so a repeat here
            // is always a known field; last-wins would silently drop the first.
            if seen_fields.contains(&field.name) {
                return Err(Self::invalid_import_error_at(
                    DiagnosticId::DuplicateImportField,
                    field.span,
                )
                .with_arg("field", field_name));
            }
            seen_fields.push(field.name);

            // Field names are keyword identities resolved through the reader
            // pack, so only the active locale's own words are accepted.
            match self.import_field_identity(&field_name) {
                Some(radix_lexer::KeywordId::Ex) => {
                    path = Some(self.parse_string()?);
                    path_span = Some(self.previous_span());
                }
                Some(radix_lexer::KeywordId::Visibilitas) => {
                    visibility = self.parse_import_visibility_value()?;
                }
                Some(radix_lexer::KeywordId::Nomen) => {
                    name = Some(self.parse_decl_name()?);
                }
                Some(radix_lexer::KeywordId::Ut) => {
                    alias = Some(self.parse_ident()?);
                }
                Some(radix_lexer::KeywordId::Omnia) => {
                    wildcard_alias = Some(self.parse_ident()?);
                }
                _ => return Err(self.unknown_import_field_error(&field_name, field.span)),
            }

            if !self.consume_item_separator(&TokenKind::RBrace, "import_fields")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ImportRecordEnd)?;

        let Some(path) = path else {
            return Err(self.invalid_import_error(DiagnosticId::MissingImportSource));
        };
        let path_span = path_span.unwrap_or_else(|| self.previous_span());

        let kind = if let Some(wildcard_alias) = wildcard_alias {
            if name.is_some() || alias.is_some() {
                return Err(self.invalid_import_error(DiagnosticId::MixedWildcardAndNamedImport));
            }
            ImportKind::Wildcard {
                alias: wildcard_alias,
            }
        } else {
            let inferred = name.is_none();
            let name = match name {
                Some(name) => name,
                None => self.infer_import_name(path, path_span)?,
            };
            ImportKind::Named {
                name,
                alias,
                inferred,
            }
        };

        Ok((path, visibility, kind, ImportClause::Record))
    }

    /// Read a record-field spelling without canonicalizing it before the locale check.
    ///
    /// Dedicated `Ex`/`Ut` tokens are projected to the active surface; other words retain their
    /// authored symbols so `unknown_import_field_error` can distinguish wrong-locale spellings.
    pub(super) fn parse_import_field_name(&mut self) -> Result<Ident, ParseError> {
        let token = self.advance_non_keyword();
        let span = token.span;
        match token.kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => Ok(Ident { name: sym, span }),
            TokenKind::Ex => {
                Ok(self.keyword_ident(&self.keyword_surface(radix_lexer::KeywordId::Ex), span))
            }
            TokenKind::Ut => {
                Ok(self.keyword_ident(&self.keyword_surface(radix_lexer::KeywordId::Ut), span))
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::ImportFieldName,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("expected", "identifier")),
        }
    }

    /// The keyword identity an import record field word claims on the active
    /// reader surface, if any.
    ///
    /// Resolves through the pack (`from` is `ex` in en), so a word the pack does
    /// not declare for one of the five field identities claims nothing.
    pub(super) fn import_field_identity(&self, word: &str) -> Option<radix_lexer::KeywordId> {
        let key = self.keyword_claim_id_for_text(word)?;
        IMPORT_FIELD_KEYS
            .iter()
            .copied()
            .find(|field| *field == key)
    }

    /// `unknown_import_field`, or `wrong_locale_import_field` when the word is
    /// a foreign locale's import field spelling (canonical Latin or another installed pack).
    pub(super) fn unknown_import_field_error(
        &self,
        word: &str,
        span: radix_lexer::Span,
    ) -> ParseError {
        let mut candidates = Vec::new();
        if self.keyword_surface == KeywordSurfaceMode::PackAuthoritative
            && let Some(latin) = IMPORT_FIELD_KEYS
                .iter()
                .copied()
                .find(|field| field.canonical_key() == word)
        {
            candidates.push(latin);
        }
        for id in radix_lexer::lookup_foreign_import_field_surfaces(word) {
            if !candidates.contains(&id) {
                candidates.push(id);
            }
        }
        let mut resolved = candidates.into_iter().filter_map(|id| {
            let expected = self.expected_keyword_surface_for_hint(id.canonical_key())?;
            (expected != word).then_some(expected)
        });
        if let Some(expected) = resolved.next()
            && resolved.next().is_none()
        {
            return Self::invalid_import_error_at(DiagnosticId::WrongLocaleImportField, span)
                .with_arg("field", word)
                .with_arg("expected", expected);
        }
        Self::invalid_import_error_at(DiagnosticId::UnknownImportField, span)
    }

    /// Read the sole explicit visibility value, `publica`; omission elsewhere means private.
    pub(super) fn parse_import_visibility_value(&mut self) -> Result<Visibility, ParseError> {
        if self.eat_keyword_ident(TokenKind::Publica) {
            Ok(Visibility::Public)
        } else {
            Err(self.invalid_import_error(DiagnosticId::InvalidImportVisibility))
        }
    }

    /// Whether the token after a source starts the canonical `sit` import shape rather than a
    /// following local declaration. Braced patterns are distinct except when their closing brace
    /// is followed by a binding store. A normal typed `sit` declaration has two name-shaped slots
    /// after its keyword and is left for the statement parser.
    pub(super) fn import_let_starts_binding(&self) -> bool {
        if self.peek_at(1).kind == TokenKind::LBrace {
            let mut offset = 2;
            let mut depth = 1_u32;
            while depth > 0 {
                match &self.peek_at(offset).kind {
                    TokenKind::LBrace => depth += 1,
                    TokenKind::RBrace => depth -= 1,
                    TokenKind::Eof => return false,
                    _ => {}
                }
                offset += 1;
            }
            return !matches!(
                &self.peek_at(offset).kind,
                TokenKind::Assign
                    | TokenKind::ConversioAssign
                    | TokenKind::ConversioShapedAssign
                    | TokenKind::AwaitAssign
            );
        }

        Self::is_import_binding_name(&self.peek_at(1).kind)
            && (self.raw_newline_between_words(1, 2)
                || !Self::is_import_binding_name(&self.peek_at(2).kind))
    }

    /// Parse the members inside a canonical braced selective-import pattern. This mirrors the
    /// existing flat object binding pattern: nonempty, comma-separated, no rest member, and no
    /// trailing comma. An alias names the local binding while the first identifier remains the
    /// exported member name.
    pub(super) fn parse_braced_selective_import_members(
        &mut self,
    ) -> Result<Vec<ImportValueBinding>, ParseError> {
        let mut members = Vec::new();
        if self.check(&TokenKind::RBrace) {
            return Err(self.invalid_import_error(DiagnosticId::ParseSelectiveImportMissingMember));
        }
        loop {
            if self.check_keyword_ident(TokenKind::Ceteri) {
                return Err(self.invalid_import_error(DiagnosticId::SelectiveImportRestRefused));
            }
            members.push(self.parse_import_value_binding()?);
            if !self.eat(&TokenKind::Comma) {
                if self.check(&TokenKind::Star) {
                    return Err(
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    );
                }
                if Self::is_import_binding_name(&self.peek().kind) && !self.is_import_alias_marker()
                {
                    return Err(self.missing_import_separator_error());
                }
                break;
            }
            if self.check(&TokenKind::RBrace) {
                return Err(self.invalid_import_error(DiagnosticId::SelectiveImportTrailingComma));
            }
        }
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SelectiveImportPatternEnd)?;
        Ok(members)
    }

    /// Whether the word after an import source opens the next import
    /// (`importa ex …` / `importa {`) rather than naming this one's binding.
    ///
    /// Without this, a default-named import followed by another import
    /// could swallow the next line's `importa` as its binding. This non-consuming lookahead also
    /// recognizes a following target-native import, not just the two untargeted forms.
    pub(super) fn at_following_import_decl(&self) -> bool {
        self.check_keyword_ident(TokenKind::Importa)
            && (self.keyword_ident_at(1) == Some(TokenKind::Ex)
                || self.peek_at(1).kind == TokenKind::LBrace
                || self.at_import_target_slot(1))
    }

    /// Whether the current word opens a declaration rather than naming a bare import binding.
    ///
    /// These heads are keyword identities spelled as identifiers, so the bare binding slot would
    /// otherwise accept one as its name. A following declaration name that claims a token-bearing
    /// keyword (`kernel at …`, `class at …`, `mut at ← …`) also makes the continuation lookahead
    /// read the pair as a following declaration, leaving the head word and destroying the
    /// declaration's remainder. Keyword-named sugar bindings remain expressible through the
    /// canonical `sit`-marked form. `importa` is excluded separately by
    /// [`Self::at_following_import_decl`].
    pub(super) fn at_declaration_head(&self) -> bool {
        self.at_answer_decl_head()
            || matches!(
                self.current_keyword_ident(),
                Some(
                    TokenKind::Discretio
                        | TokenKind::Fixum
                        | TokenKind::Varia
                        | TokenKind::De
                        | TokenKind::Functio
                        | TokenKind::Nucleum
                        | TokenKind::Genus
                        | TokenKind::Implendum
                        | TokenKind::Ordo
                        | TokenKind::Sit
                        | TokenKind::Typus
                        | TokenKind::Schema
                        | TokenKind::Proba
                        | TokenKind::Probandum
                )
            )
    }

    /// Whether a token may occupy an import binding name slot.
    ///
    /// Word-shaped tokens are candidates; dedicated keywords follow declaration-name policy.
    /// The eventual `parse_decl_name` call still checks contextual ownership. `ut` is excluded
    /// separately in the selective member parser, where it is the alias marker.
    pub(super) fn is_import_binding_name(kind: &TokenKind) -> bool {
        match kind {
            TokenKind::Ident(_) | TokenKind::Underscore(_) | TokenKind::Tag => true,
            kind => keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind).is_some(),
        }
    }

    /// Whether a `fixum` keyword after the import source opens a selective
    /// member list instead of starting a following `fixum` statement.
    ///
    /// The following-statement reading wins when the token after `fixum` is a
    /// name followed by an expression continuation (`sit count ← …`, typed
    /// declarations, postfix access). The selective reading wins when the list
    /// is closed or continued (`fixum` at EOF, `fixum dic,`), a wildcard or
    /// orphaned `ut` member is attempted, or the first member is followed by
    /// an alias or a declaration keyword.
    pub(super) fn import_const_starts_selective_list(&self) -> bool {
        match &self.peek_at(1).kind {
            TokenKind::Eof | TokenKind::Comma | TokenKind::Star | TokenKind::Ut => true,
            // `ut` lexes as an identifier and claims the alias marker by
            // identity; a spelled `fixum … ut …` is a member with no name.
            TokenKind::Ident(_) if self.keyword_ident_at(1) == Some(TokenKind::Ut) => true,
            kind if Self::is_import_binding_name(kind) => match &self.peek_at(2).kind {
                TokenKind::Ut | TokenKind::Eof | TokenKind::Comma | TokenKind::Star => true,
                TokenKind::Ident(_) => self.keyword_ident_at(2).is_some(),
                _ => false,
            },
            _ => false,
        }
    }

    /// Parse a nonempty selective binding list after its `fixum` introducer.
    ///
    /// Unlike delimited item lists, this list permits a trailing comma before a following
    /// declaration or EOF. After a comma, keyword lookahead ends the list instead of consuming
    /// that declaration. Wildcard mixing, missing members, and missing commas have import-specific
    /// or shared item-list diagnostics; no names are resolved here.
    pub(super) fn parse_selective_import_members(
        &mut self,
    ) -> Result<Vec<ImportValueBinding>, ParseError> {
        let mut members = Vec::new();
        loop {
            if members.is_empty() && !Self::is_import_binding_name(&self.peek().kind) {
                // The first member is mandatory; an empty list is malformed.
                return Err(match self.peek().kind {
                    TokenKind::Star => {
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    }
                    _ => self.invalid_import_error(DiagnosticId::ParseSelectiveImportMissingMember),
                });
            }
            members.push(self.parse_import_value_binding()?);
            if !self.eat(&TokenKind::Comma) {
                if matches!(self.peek().kind, TokenKind::Star) {
                    return Err(
                        self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing)
                    );
                }
                if self.import_value_member_starts_here() {
                    return Err(self.missing_import_separator_error());
                }
                break;
            }
            if !self.import_value_member_starts_here() {
                break; // trailing comma
            }
        }
        Ok(members)
    }

    /// Whether the current token can start another selective member after a
    /// comma. Keywords are excluded so a following declaration is not consumed
    /// as a member after a trailing comma; `*` is admitted so a wildcard
    /// attempt inside the list reports the structured mixing diagnostic.
    pub(super) fn import_value_member_starts_here(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Ident(sym) => self
                .keyword_claim_key(*sym)
                .and_then(lookup_keyword_spec)
                .is_none(),
            TokenKind::Underscore(_) | TokenKind::Star => true,
            _ => false,
        }
    }

    /// Parse one selective member and optional alias, retaining a span over both names.
    /// `alias == None` means the imported name is also the local binding name.
    pub(super) fn parse_import_value_binding(&mut self) -> Result<ImportValueBinding, ParseError> {
        let start = self.current_span();
        let name = self.parse_import_value_binding_name()?;
        let alias = if self.eat_keyword_ident(TokenKind::Ut) {
            Some(self.parse_import_value_binding_name()?)
        } else {
            None
        };
        let span = start.merge(self.previous_span());
        Ok(ImportValueBinding { name, alias, span })
    }

    /// Read a declaration-name slot except `ut` (the alias marker) and wildcard mixing.
    /// Keyword-shaped names otherwise follow the shared declaration-name policy.
    pub(super) fn parse_import_value_binding_name(&mut self) -> Result<Ident, ParseError> {
        let kind = &self.peek().kind;
        if matches!(kind, TokenKind::Star) {
            return Err(self.invalid_import_error(DiagnosticId::SelectiveImportWildcardMixing));
        }
        if self.is_import_alias_marker() || !Self::is_import_binding_name(kind) {
            return Err(self.invalid_import_error(DiagnosticId::SelectiveImportBindingExpected));
        }
        self.parse_decl_name()
    }

    /// Whether the current token is the `ut` alias marker — as a dedicated
    /// token or by keyword identity — which is not a legal member name.
    pub(super) fn is_import_alias_marker(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ut) || self.keyword_ident_at(0) == Some(TokenKind::Ut)
    }

    /// Whether the token after a candidate import binding continues an
    /// expression, making the identifier the start of a following statement.
    ///
    /// A named binding is followed by `ut` (alias), a keyword or `@` (next
    /// declaration), or EOF. A continuation token (member access, call, indexing, operators,
    /// assignment) or an ordinary identifier means the word belongs to a
    /// following statement, so the import binding is inferred from the path
    /// instead.
    pub(super) fn import_binding_continues_expression(&self) -> bool {
        if self.at_answer_decl_head_at(1) {
            return false;
        }
        match &self.peek_at(1).kind {
            TokenKind::Ut | TokenKind::Eof | TokenKind::At | TokenKind::Tag => false,
            TokenKind::Ident(sym) => {
                let Some(latin) = self.keyword_claim_key(*sym) else {
                    return true;
                };
                lookup_keyword_spec(latin)
                    .and_then(|spec| spec.token_kind.as_ref())
                    .is_none()
            }
            _ => true,
        }
    }

    /// Infer and intern a normal import's binding from the last slash/colon-delimited segment.
    ///
    /// Removes trailing `.fab` suffixes, then applies the local character and canonical-keyword
    /// checks below. The inferred name uses the source string's span, since no name token exists.
    /// Invalid/empty names return `import_name_inference_failed`; no filesystem lookup occurs.
    pub(super) fn infer_import_name(
        &mut self,
        path: radix_lexer::Symbol,
        span: radix_lexer::Span,
    ) -> Result<Ident, ParseError> {
        let path_text = self.interner.resolve(path).to_owned();
        let segment = path_text
            .rsplit('/')
            .next()
            .and_then(|segment| segment.rsplit(':').next())
            .unwrap_or(&path_text)
            .trim_end_matches(".fab")
            .to_owned();

        if !Self::valid_inferred_import_name(&segment)
            || Self::inferred_import_name_is_reserved(&segment)
        {
            return Err(Self::invalid_import_error_at(
                DiagnosticId::ImportNameInferenceFailed,
                span,
            )
            .with_arg("path", path_text.clone()));
        }

        Ok(Ident {
            name: self.interner.intern(&segment),
            span,
        })
    }

    /// Accept a nonempty Unicode alphabetic/underscore head and alphanumeric/underscore tail.
    /// This local inference predicate is not a fresh lexer pass over the candidate name.
    pub(super) fn valid_inferred_import_name(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        (first == '_' || first.is_alphabetic()) && chars.all(|ch| ch == '_' || ch.is_alphanumeric())
    }

    /// Check canonical registry words against declaration-name policy, not active-pack spellings.
    pub(super) fn inferred_import_name_is_reserved(name: &str) -> bool {
        lookup_keyword_spec(name)
            .and_then(|spec| spec.token_kind.as_ref())
            .is_some_and(|kind| {
                keyword_allowed_as_ident(KeywordOwner::DeclarationName, kind).is_none()
            })
    }

    /// Construct an import error at the next non-trivia token without consuming or recording it.
    pub(super) fn invalid_import_error(&self, id: DiagnosticId) -> ParseError {
        Self::invalid_import_error_at(id, self.current_span())
    }

    pub(super) fn import_selective_braces_error(&self) -> ParseError {
        let mut error = self.invalid_import_error(DiagnosticId::ImportSelectiveBracesRequired);
        for keyword in [
            radix_lexer::KeywordId::Importa,
            radix_lexer::KeywordId::Ex,
            radix_lexer::KeywordId::Sit,
        ] {
            error = error.with_arg(keyword.canonical_key(), self.keyword_surface(keyword));
        }
        error
    }

    /// Use the common item-list failure shape while identifying the undelimited selective list.
    pub(super) fn missing_import_separator_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ItemListMissingSeparator,
            ParseErrorKind::Expected,
            self.current_span(),
        )
        .with_arg("family", "item_list")
        .with_arg("position", "selective_import_members")
        .with_arg("expected", "comma between items")
    }

    /// Attach an import diagnostic identity to an explicit source span for caller-owned recovery.
    pub(super) fn invalid_import_error_at(id: DiagnosticId, span: radix_lexer::Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::ImportInvalid, span)
    }

    /// Diagnose the removed explicit-private import marker; privacy is now the omitted default.
    pub(super) fn removed_import_visibility_error(span: radix_lexer::Span) -> ParseError {
        Self::invalid_import_error_at(DiagnosticId::ImportPrivateRemoved, span)
    }
}
