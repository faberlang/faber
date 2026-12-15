//! Test-suite declarations (`describe`/`test`): suites, cases, hooks, and modifiers.

use super::*;

impl Parser {
    // TEST DECLARATIONS

    /// Parse test suite declaration.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    /// probandum := `probandum` string proba-modifier* '{' probandum-body '}'
    /// probandum-body := (setup | proba | nested-probandum)*
    /// setup := (`praepara`|`praeparabit`|`postpara`|`postparabit`) `omnia`? `fiet`? block
    /// ```
    ///
    /// Suite names are interned strings. Setup hooks, tests, and nested suites are stored in
    /// separate vectors rather than a single interleaved member sequence. Suite/member syntax
    /// errors propagate; ordinary test and hook blocks use the block parser's local recovery.
    /// A hook header orders `omnia` before `fiet`; `fiunt` is refused by name because a hook
    /// completes once rather than streaming. The authored `fiet` marker records the same
    /// asynchronous hook kind as the legacy single-word `praeparabit`/`postparabit`.
    pub(super) fn parse_describe_decl(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        if self.in_test_body {
            self.errors.push(ParseError::from_id(
                DiagnosticId::DescribeInsideTest,
                ParseErrorKind::DeclarationInvalid,
                start,
            ));
        }
        self.expect_keyword_ident(TokenKind::Probandum)?;

        let name = self.parse_string()?;
        let modifiers = self.parse_test_modifiers()?;

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::ProbandumBodyStart)?;

        let body = self.parse_describe_body()?;

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::ProbandumBodyEnd)?;

        let span = start.merge(self.previous_span());
        Ok(StmtKind::Describe(DescribeDecl {
            name,
            modifiers,
            body,
            span,
        }))
    }

    /// Partition members into hooks, tests, and nested suites, leaving the closing `}` untouched.
    ///
    /// Order is preserved within each vector only. Hook `all` is false when `omnia` is omitted;
    /// executing hooks and interpreting async hook kinds belong to test consumers, not parsing.
    /// Any other member start returns `test_case_or_setup` without local synchronization. Nested
    /// suites recurse through this path rather than the ordinary block entry's depth guard.
    fn parse_describe_body(&mut self) -> Result<DescribeBody, ParseError> {
        let mut setup = Vec::new();
        let mut tests = Vec::new();
        let mut nested = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.check_keyword_ident(TokenKind::Praepara)
                || self.check_keyword_ident(TokenKind::Praeparabit)
                || self.check_keyword_ident(TokenKind::Postpara)
                || self.check_keyword_ident(TokenKind::Postparabit)
            {
                let start = self.current_span();
                let mut kind = if self.eat_keyword_ident(TokenKind::Praepara) {
                    TestHookKind::Setup
                } else if self.eat_keyword_ident(TokenKind::Praeparabit) {
                    TestHookKind::SetupAsync
                } else if self.eat_keyword_ident(TokenKind::Postpara) {
                    TestHookKind::Teardown
                } else if self.eat_keyword_ident(TokenKind::Postparabit) {
                    TestHookKind::TeardownAsync
                } else {
                    return Err(self.expected_issue_with_keywords(
                        DiagnosticId::ExpectedPraeparaHook,
                        self.current_span(),
                        &[
                            radix_lexer::KeywordId::Praepara,
                            radix_lexer::KeywordId::Praeparabit,
                            radix_lexer::KeywordId::Postpara,
                            radix_lexer::KeywordId::Postparabit,
                        ],
                    ));
                };
                let all = self.eat_keyword_ident(TokenKind::Omnia);
                let posture_async = if self.eat_keyword_ident(TokenKind::Fiet) {
                    if self.at_generator_posture() {
                        return Err(Self::generator_posture_refused(
                            DiagnosticId::HookGeneratorRefused,
                            ParseErrorKind::DeclarationInvalid,
                            self.current_span(),
                        ));
                    }
                    true
                } else if self.at_generator_posture() {
                    return Err(Self::generator_posture_refused(
                        DiagnosticId::HookGeneratorRefused,
                        ParseErrorKind::DeclarationInvalid,
                        self.current_span(),
                    ));
                } else {
                    false
                };
                if posture_async {
                    kind = match kind {
                        TestHookKind::Setup => TestHookKind::SetupAsync,
                        TestHookKind::Teardown => TestHookKind::TeardownAsync,
                        other => other,
                    };
                }
                let body = self.parse_block()?;
                let span = start.merge(self.previous_span());
                setup.push(TestHookBlock {
                    kind,
                    all,
                    body,
                    span,
                });
            } else if self.check_keyword_ident(TokenKind::Probandum) {
                if let StmtKind::Describe(test) = self.parse_describe_decl()? {
                    nested.push(test);
                }
            } else if self.check_keyword_ident(TokenKind::Proba) {
                let case = self.parse_test_case()?;
                tests.push(case);
            } else {
                return Err(ParseError::from_id(
                    DiagnosticId::TestCaseOrSetup,
                    ParseErrorKind::Expected,
                    self.current_span(),
                )
                .with_arg("proba", "proba")
                .with_arg("probandum", "probandum")
                .with_arg("setup", "praepara"));
            }
        }

        Ok(DescribeBody {
            setup,
            tests,
            nested,
        })
    }

    /// Parse a named case with modifiers and a required ordinary statement block.
    ///
    /// Used by both statement dispatch and suite bodies; neither path executes the case. The case
    /// span includes its introducer, modifiers, and block, which may carry recovered diagnostics.
    pub(super) fn parse_test_case(&mut self) -> Result<TestCase, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Proba)?;

        let name = self.parse_string()?;

        let modifiers = self.parse_test_modifiers()?;
        let is_async = self.eat_keyword_ident(TokenKind::Fiet);
        if self.at_generator_posture() {
            return Err(Self::generator_posture_refused(
                DiagnosticId::HookGeneratorRefused,
                ParseErrorKind::DeclarationInvalid,
                self.current_span(),
            ));
        }

        let was_in_test = std::mem::replace(&mut self.in_test_body, true);
        let body = self.parse_block();
        self.in_test_body = was_in_test;
        let body = body?;

        let span = start.merge(self.previous_span());
        Ok(TestCase {
            is_async,
            modifiers,
            name,
            body,
            span,
        })
    }

    /// Preserve recognized case/suite modifiers in source order, including repeated modifiers.
    ///
    /// Stops before the first unrecognized word without consuming it; an empty vector means no
    /// modifiers. Payload syntax is checked here, but runner policy and modifier compatibility
    /// are not. String payloads stay interned and integer payloads must fit `i64`.
    fn parse_test_modifiers(&mut self) -> Result<Vec<TestModifier>, ParseError> {
        let mut modifiers = Vec::new();
        loop {
            if self.eat_keyword_ident(TokenKind::Erratur) {
                modifiers.push(TestModifier::ExpectedFailure);
            } else if self.eat_keyword_ident(TokenKind::Omitte) {
                let reason = self.parse_string()?;
                modifiers.push(TestModifier::Skip(reason));
            } else if self.eat_keyword_ident(TokenKind::Futurum) {
                let reason = self.parse_string()?;
                modifiers.push(TestModifier::Future(reason));
            } else if self.eat_keyword_ident(TokenKind::Solum) {
                modifiers.push(TestModifier::Only);
            } else if self.eat_keyword_ident(TokenKind::Tag) {
                let tag = self.parse_string()?;
                modifiers.push(TestModifier::Tag(tag));
            } else if self.eat_keyword_ident(TokenKind::Temporis) {
                let n = self.parse_test_modifier_integer("temporis")?;
                modifiers.push(TestModifier::Timeout(n));
            } else if self.eat_keyword_ident(TokenKind::Metior) {
                modifiers.push(TestModifier::Measure);
            } else if self.eat_keyword_ident(TokenKind::Repete) {
                let n = self.parse_test_modifier_integer("repete")?;
                modifiers.push(TestModifier::Repeat(n));
            } else if self.eat_keyword_ident(TokenKind::Fragilis) {
                let n = self.parse_test_modifier_integer("fragilis")?;
                modifiers.push(TestModifier::Flaky(n));
            } else if self.eat_keyword_ident(TokenKind::SolumIn) {
                let env = self.parse_string()?;
                modifiers.push(TestModifier::OnlyIn(env));
            } else {
                break;
            }
        }
        Ok(modifiers)
    }

    /// Require a nonnegative lexer integer fitting `i64`, with the modifier named in any error.
    ///
    /// This checks representation only: zero is accepted and no timeout/repetition policy is
    /// applied. An out-of-range token is consumed; a noninteger remains for caller-owned recovery.
    fn parse_test_modifier_integer(&mut self, modifier: &'static str) -> Result<i64, ParseError> {
        match self.peek().kind {
            TokenKind::Integer(n) => {
                self.advance();
                i64::try_from(n).map_err(|_| {
                    ParseError::from_id(
                        DiagnosticId::TestModifierIntegerOutOfRange,
                        ParseErrorKind::Unexpected,
                        self.previous_span(),
                    )
                    .with_arg("modifier", modifier)
                })
            }
            _ => Err(ParseError::from_id(
                DiagnosticId::TestModifierInteger,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("modifier", modifier)),
        }
    }
}
