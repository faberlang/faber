//! Annotation family dispatch and locale spelling checks.

use super::*;

impl Parser {
    /// Return the active pack's spelling when `raw` is a registered annotation
    /// family written in its undeclared Latin form.
    ///
    /// Ordinary extension annotations remain statement annotations. A spelling
    /// that the registry already identifies as annotation-owned is different:
    /// accepting its canonical Latin form under a translated pack would make a
    /// mixed-locale file look valid while bypassing the pack surface gate. `None` means the raw
    /// word is already claimable or not an annotation-owned registry word, apart from the explicit
    /// `conversion` alias check below. A returned spelling is the diagnostic's expected form.
    fn untranslated_annotation_spelling(&self, raw: &str) -> Option<String> {
        // `conversion` is the English surface of the canonical `conversion`
        // annotation. In registry-direct (Latin) mode the raw fallback would
        // otherwise claim this undeclared alias before the locale gate sees it.
        if raw == radix_lexer::KeywordId::Conversion.canonical_key()
            && self
                .reader_keyword_latin_keys
                .get(raw)
                .and_then(|key| radix_lexer::KeywordId::from_canonical_key(key))
                != Some(radix_lexer::KeywordId::Conversio)
        {
            return Some(self.keyword_surface(radix_lexer::KeywordId::Conversio));
        }

        let claim = self.keyword_claim_key_for_text(raw);
        // Explicit pack claims win over the registry fallback, including self-claims.
        if self.reader_keyword_latin_keys.contains_key(raw) {
            return None;
        }
        if claim.is_none()
            || (self.keyword_surface == KeywordSurfaceMode::RegistryDirect && claim == Some(raw))
        {
            if let Some(id) = lookup_foreign_annotation_family_surface(raw) {
                let expected = self.keyword_surface(id);
                if expected != raw {
                    return Some(expected);
                }
            }
        }
        if claim.is_some()
            && !(self.keyword_surface == KeywordSurfaceMode::RegistryDirect && claim == Some(raw))
        {
            return None;
        }

        let spec = lookup_keyword_spec(raw)?;
        // `ad` remains a valid handler opener under registry-direct fallback;
        // its shared token is not the `responsum` annotation family identity.
        if claim == Some(raw) && spec.token_kind.as_ref() == Some(&TokenKind::Ad) {
            return None;
        }
        let annotation_owned = AnnotationFamily::from_keyword_id(spec.id).is_some()
            || matches!(spec.scope, KeywordScope::Annotation)
            || matches!(
                spec.scope,
                KeywordScope::Contextual(owners)
                    if owners.contains(&KeywordOwner::AnnotationName)
            )
            || spec.token_kind.as_ref() == Some(&TokenKind::Ad);
        if !annotation_owned {
            return None;
        }
        // The handler annotation's expected spelling is its own registry
        // row's, not the route opener row the shared token identity points at.
        let expected_key = if spec.token_kind.as_ref() == Some(&TokenKind::Ad) {
            radix_lexer::KeywordId::Responsum.canonical_key()
        } else {
            spec.text
        };
        let expected = self
            .reader_keyword_surfaces
            .get(expected_key)
            .cloned()
            .unwrap_or_else(|| expected_key.to_owned());
        (expected != raw).then_some(expected)
    }

    /// Parse one annotation after `@`, selecting structured forms before generic fallbacks.
    ///
    /// Claimed names are canonicalized for AST identity, but dispatch first checks the authored
    /// spelling against the reader surface. Otherwise a canonicalized wrong-locale name could be
    /// mistaken for an authorized structured annotation. Unknown sugar preserves raw argument
    /// tokens; unknown braced forms parse named expression/type fields, not raw token payloads.
    pub(super) fn parse_annotation_kind(&mut self) -> Result<AnnotationKind, ParseError> {
        // Capture the annotation-name spelling as authored: the dispatch below
        // is surface-gated, so it must see the spelling before
        // `parse_annotation_name` canonicalizes declared spellings to their
        // latin key.
        let raw_annotation_name = match self.peek().kind {
            TokenKind::Ident(sym) | TokenKind::Underscore(sym) => {
                Some(self.interner.resolve(sym).to_owned())
            }
            _ => None,
        };
        if let Some(raw) = raw_annotation_name.as_deref()
            && let Some(expected) = self.untranslated_annotation_spelling(raw)
        {
            return Err(self
                .invalid_annotation_error(DiagnosticId::WrongLocaleAnnotation)
                .with_arg("annotation", raw)
                .with_arg("expected", expected));
        }
        let name = self.parse_annotation_name()?;

        // Dispatch on the consumed annotation name's keyword identity (any
        // reader locale), not the current token (which is already past it).
        // The claim routes through the pack-authoritative surface gate: a
        // keyword annotation dispatches only for spellings the active surface
        // declared (registry-direct surfaces resolve every spelling). Token-
        // shaped keyword tokens (hand-built streams) are declared by
        // construction.
        let annotation_claim_key = match raw_annotation_name.as_deref() {
            Some(raw) => self.keyword_claim_key_for_text(raw),
            None => Some(self.interner.resolve(name.name)),
        };
        let annotation_identity = annotation_claim_key
            .and_then(|latin| lookup_keyword_spec(latin).and_then(|spec| spec.token_kind.clone()));

        if matches!(
            annotation_identity.as_ref(),
            Some(TokenKind::Futura | TokenKind::Cursor)
        ) {
            let (key, id) = if matches!(annotation_identity.as_ref(), Some(TokenKind::Futura)) {
                (
                    radix_lexer::KeywordId::Futura,
                    DiagnosticId::FutureAnnotationRetired,
                )
            } else {
                (
                    radix_lexer::KeywordId::Cursor,
                    DiagnosticId::CursorAnnotationRetired,
                )
            };
            return Err(
                ParseError::from_id(id, ParseErrorKind::DeclarationInvalid, name.span)
                    .with_arg("keyword", self.keyword_surface(key)),
            );
        }

        // Nucleum is structured in both sugar and braced forms, not an
        // untyped argument or a raw braced field.
        if matches!(annotation_identity, Some(TokenKind::Nucleum)) {
            return self.parse_kernel_annotation();
        }

        // `@ conversion` is a bare marker on the function declaration prefix.
        // The ordered concrete pair is derived from the function signature by
        // semantic enrollment; the old typed union-arm payload is retracted.
        // A kernel head names a device kernel, not a host conversion row, so reject that pair
        // here rather than deriving a host conversion from a kernel signature.
        if matches!(annotation_identity, Some(TokenKind::Conversio)) {
            if self.eat(&TokenKind::LBrace) && !self.eat(&TokenKind::RBrace) {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                    .with_arg("context", AnnotationFamily::Conversion.at_label()));
            }
            if self.at_kernel_decl_head() {
                return Err(self.invalid_annotation_error(DiagnosticId::ConversionKernelHead));
            }
            if self.current_keyword_ident() != Some(TokenKind::Functio) {
                return Err(self
                    .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                    .with_arg("context", "@ conversio"));
            }
            return Ok(AnnotationKind::Conversion);
        }

        // Route registration needs a typed route/span payload for semantic checks, so it must
        // not fall through to a generic statement annotation with unvalidated raw arguments.
        // The handler annotation owns the `responsum` registry identity; a
        // pack that spells it (en: `answer`) dispatches only through that row,
        // so the opener spelling (`call`) cannot pose as a handler. A surface
        // without an annotation row (Latin, which spells the opener and the
        // annotation with one word) keeps dispatching through the shared `ad`
        // identity, and registry-direct surfaces resolve every spelling.
        let annotation_claim_id =
            annotation_claim_key.and_then(radix_lexer::KeywordId::from_canonical_key);
        let responsum_key = radix_lexer::KeywordId::Responsum.canonical_key();
        let annotation_dispatchable = annotation_claim_id
            == Some(radix_lexer::KeywordId::Responsum)
            || (annotation_claim_id == Some(radix_lexer::KeywordId::Ad)
                && match self.keyword_surface {
                    KeywordSurfaceMode::RegistryDirect => true,
                    KeywordSurfaceMode::PackAuthoritative => self
                        .reader_keyword_surfaces
                        .get(responsum_key)
                        .is_none_or(|surface| surface == responsum_key),
                });
        if annotation_dispatchable {
            return self.parse_route_annotation();
        }

        if AnnotationFamily::from_symbol(name.name, &self.interner)
            == Some(AnnotationFamily::Shared)
        {
            if self.eat(&TokenKind::LBrace) {
                if !self.eat(&TokenKind::RBrace) {
                    return Err(self
                        .invalid_annotation_error(DiagnosticId::UnexpectedAnnotationToken)
                        .with_arg("context", AnnotationFamily::Shared.at_label()));
                }
            } else {
                self.expect_annotation_end("unexpected token after @ commune")?;
            }
            return Ok(AnnotationKind::Statement(AnnotationStmt {
                name,
                family: Some(AnnotationFamily::Shared),
                args: Vec::new(),
            }));
        }

        if matches!(annotation_identity, Some(TokenKind::Radix))
            && !self.deprecated_radix_annotations.contains(&name.span)
        {
            self.deprecated_radix_annotations.push(name.span);
        }

        if self.check(&TokenKind::LBrace) {
            return self.parse_braced_annotation(name);
        }

        if matches!(
            annotation_identity,
            Some(TokenKind::Faber | TokenKind::Radix)
        ) {
            self.seal_annotation_enum_word(&[
                radix_lexer::KeywordId::Typus,
                radix_lexer::KeywordId::Lane,
                radix_lexer::KeywordId::Obsoletum,
                radix_lexer::KeywordId::Permitte,
                radix_lexer::KeywordId::Mone,
                radix_lexer::KeywordId::Nega,
                radix_lexer::KeywordId::Backward,
                radix_lexer::KeywordId::Contract,
            ])?;
        }

        match annotation_identity {
            Some(TokenKind::Cli) => return self.parse_cli_annotation(),
            Some(TokenKind::Imperium) => return self.parse_command_annotation(),
            Some(TokenKind::Optio) => return self.parse_option_annotation(),
            Some(TokenKind::Operandus) => return self.parse_operand_annotation(),
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_annotation_ident_is(TokenKind::Typus) =>
            {
                return self.parse_radix_type_domain_annotation();
            }
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_keyword_id_is(radix_lexer::KeywordId::Lane) =>
            {
                return self.parse_radix_lane_annotation();
            }
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_keyword_id_is(radix_lexer::KeywordId::Obsoletum) =>
            {
                return self.parse_faber_deprecated_annotation();
            }
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_keyword_id_is(radix_lexer::KeywordId::Permitte) =>
            {
                return self.parse_faber_diagnostic_annotation(DiagnosticDirectiveLevel::Allow);
            }
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_keyword_id_is(radix_lexer::KeywordId::Mone) =>
            {
                return self.parse_faber_diagnostic_annotation(DiagnosticDirectiveLevel::Warn);
            }
            Some(TokenKind::Faber | TokenKind::Radix)
                if self.next_keyword_id_is(radix_lexer::KeywordId::Nega) =>
            {
                return self.parse_faber_diagnostic_annotation(DiagnosticDirectiveLevel::Deny);
            }
            Some(TokenKind::Faber | TokenKind::Radix) if self.next_exact_word_is("kernel") => {
                return self.parse_faber_kernel_annotation();
            }
            Some(TokenKind::Publica) => {
                self.expect_annotation_end("unexpected token after @ publica")?;
                return Ok(AnnotationKind::Public);
            }
            Some(TokenKind::Protecta) => {
                self.expect_annotation_end("unexpected token after @ protecta")?;
                return Ok(AnnotationKind::Protected);
            }
            Some(TokenKind::Privata) => {
                self.expect_annotation_end("unexpected token after @ privata")?;
                return Ok(AnnotationKind::Private);
            }
            Some(TokenKind::Interna) => {
                self.expect_annotation_end("unexpected token after @ interna")?;
                return Ok(AnnotationKind::Internal);
            }
            _ => {}
        }

        let mut args = Vec::new();
        let family = AnnotationFamily::from_symbol(name.name, &self.interner);

        while self.is_annotation_arg() {
            // Availability sugar permits the reason before or after the target.
            // Seal both unfilled slots, without inspecting translation templates.
            if (family == Some(AnnotationFamily::Translate) && args.is_empty())
                || (family == Some(AnnotationFamily::Unimplemented)
                    && (!args
                        .iter()
                        .any(|arg: &radix_lexer::Token| matches!(arg.kind, TokenKind::Ident(_)))
                        || !args.iter().any(|arg: &radix_lexer::Token| {
                            matches!(arg.kind, TokenKind::String(_))
                        })))
            {
                self.seal_annotation_value_word()?;
            }
            if matches!(
                family,
                Some(
                    AnnotationFamily::Version
                        | AnnotationFamily::Description
                        | AnnotationFamily::Alias
                        | AnnotationFamily::ShaderContract
                )
            ) {
                self.seal_annotation_value_word()?;
            }
            use radix_lexer::KeywordId as K;
            let enum_slot: &[K] = match (family, args.len()) {
                (Some(AnnotationFamily::Faber | AnnotationFamily::Radix), 0) => {
                    &[K::Backward, K::Contract]
                }
                (Some(AnnotationFamily::Faber | AnnotationFamily::Radix), 1) if matches!(args.first().map(|t: &radix_lexer::Token| &t.kind), Some(TokenKind::Ident(sym)) if self.interner.resolve(*sym) == K::Contract.canonical_key()) => {
                    &[K::Ordering, K::Closing, K::Sinking]
                }
                (Some(AnnotationFamily::ShaderContract), 0) => &[
                    K::VertexLayout,
                    K::Varying,
                    K::FragmentOutput,
                    K::Pipeline,
                    K::ResourceBinding,
                    K::BoundResourceBinding,
                ],
                _ => &[],
            };
            let correct_shape = match (family, args.len(), &self.peek().kind) {
                (
                    Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                    0,
                    TokenKind::Ident(_),
                )
                | (
                    Some(AnnotationFamily::Faber | AnnotationFamily::Radix),
                    1,
                    TokenKind::String(_),
                )
                | (Some(AnnotationFamily::ShaderContract), 0, TokenKind::String(_)) => true,
                _ => false,
            };
            let normalized = if correct_shape {
                self.annotation_enum_identity(enum_slot)?
            } else {
                None
            };
            let mut token = self.advance_non_keyword().clone();
            if let Some(id) = normalized {
                let sym = self.interner.intern(id.canonical_key());
                token.kind = match token.kind {
                    TokenKind::Ident(_) => TokenKind::Ident(sym),
                    TokenKind::String(_) => TokenKind::String(sym),
                    other => other,
                };
            }
            args.push(token);
        }

        if family == Some(AnnotationFamily::Description) {
            match args.first() {
                Some(token) if !matches!(token.kind, TokenKind::String(_)) => {
                    return Err(Self::expected_issue_error(
                        DiagnosticId::ExpectedStringLiteral,
                        token.span,
                    ));
                }
                None => {
                    return Err(Self::expected_issue_error(
                        DiagnosticId::ExpectedStringLiteral,
                        name.span,
                    ));
                }
                _ => {}
            }
            if let Some(token) = args.get(1) {
                return Err(ParseError::from_id(
                    DiagnosticId::UnexpectedAnnotationToken,
                    ParseErrorKind::DeclarationInvalid,
                    token.span,
                )
                .with_arg(
                    "context",
                    format!(
                        "@ {}",
                        self.keyword_surface(radix_lexer::KeywordId::Descriptio)
                    ),
                ));
            }
        }

        Ok(AnnotationKind::Statement(AnnotationStmt {
            name,
            family,
            args,
        }))
    }
}
