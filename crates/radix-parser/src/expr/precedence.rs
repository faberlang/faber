use super::*;

impl Parser {
    /// Parse one expression starting at the current token, through the assignment tier.
    ///
    /// Returns untyped syntax without requiring EOF or consuming a caller-owned list
    /// delimiter. Names remain interned and assignment targets are not checked for
    /// writability. Depth is charged here; the fold counter resets only when no other
    /// `parse_expression` context is open, so nested arguments and groups share it.
    /// Postfix conversions are enabled for this context even if an enclosing range
    /// bound suppressed them. Both context settings are restored on every result.
    ///
    /// # Errors
    ///
    /// Returns structured syntax or resource-budget errors. Migration diagnostics may
    /// also be appended to `Parser` while returning `Ok`; the enclosing parser must
    /// retain those errors. Failure is not transactional: recovery belongs to the
    /// statement/program caller, not to this entry point.
    pub(crate) fn parse_expression(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        if self.expression_contexts == 0 {
            self.folded_operators = 0;
        }
        let previous_conversion_postfix_enabled = self.conversion_postfix_enabled;
        self.conversion_postfix_enabled = true;
        self.expression_contexts = self.expression_contexts.saturating_add(1);
        let result = self.nested(
            ParseErrorKind::ExpressionInvalid,
            start,
            Self::parse_assignment,
        );
        self.expression_contexts = self.expression_contexts.saturating_sub(1);
        self.conversion_postfix_enabled = previous_conversion_postfix_enabled;
        result
    }

    /// Parse an assignment whose statement-head identifier was already claimed as a name.
    pub(crate) fn parse_head_identifier_assignment(
        &mut self,
        target: Expr,
        start: Span,
    ) -> Result<Expr, ParseError> {
        if self.expression_contexts == 0 {
            self.folded_operators = 0;
        }
        let previous = self.conversion_postfix_enabled;
        self.conversion_postfix_enabled = true;
        self.expression_contexts = self.expression_contexts.saturating_add(1);
        let result = self.nested(ParseErrorKind::ExpressionInvalid, start, |parser| {
            let expr = parser.parse_assignment_tail(target, start)?;
            if parser.check(&TokenKind::UpTack) {
                return Err(parser.invalid_expression_error(DiagnosticId::DefaultRequiresFailable));
            }
            Ok(expr)
        });
        self.expression_contexts = self.expression_contexts.saturating_sub(1);
        self.conversion_postfix_enabled = previous;
        result
    }

    /// Parse an expression that immediately precedes a statement body block
    /// (`if`, `while`, `for` source/guards, `switch`, `case`, `guard`).
    ///
    /// Prevents `ident { field ← expr }` at the outer expression depth from
    /// swallowing the statement's own braced body as a typed constructor;
    /// parenthesized expressions enter a deeper context and stay unrestricted.
    pub(crate) fn parse_expression_before_block(&mut self) -> Result<Expr, ParseError> {
        let previous = self.block_brace_barred_at;
        self.block_brace_barred_at = Some(self.expression_contexts.saturating_add(1));
        let result = self.parse_expression();
        self.block_brace_barred_at = previous;
        result
    }

    /// Parse a domain, constraint predicate, or method body expression inside a
    /// `spatium` declaration without letting a newline-led space member head
    /// act as a missing operand.
    pub(crate) fn parse_space_member_expr(&mut self) -> Result<Expr, ParseError> {
        let previous = self.space_member_expr_at;
        self.space_member_expr_at = Some(self.expression_contexts.saturating_add(1));
        let result = self.parse_expression();
        self.space_member_expr_at = previous;
        result
    }

    /// Parse a finite `spatium` axis domain, reusing `implied_range` when a
    /// locale range word unmistakably introduces an implied zero-start range.
    pub(crate) fn parse_space_axis_domain(&mut self) -> Result<Expr, ParseError> {
        if self.range_word_starts_implied_range() {
            let start = self.current_span();
            let previous = self.space_member_expr_at;
            self.space_member_expr_at = Some(self.expression_contexts.saturating_add(1));
            let result = self.nested(ParseErrorKind::Expected, start, |p| {
                p.parse_implied_range(false)
            });
            self.space_member_expr_at = previous;
            result
        } else {
            self.parse_space_member_expr()
        }
    }

    /// Run a sub-parser (such as an implied range or conversion tail) at the
    /// current expression depth while reserving `{` for the enclosing block body.
    pub(crate) fn with_block_brace_barred<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        let previous = self.block_brace_barred_at;
        self.block_brace_barred_at = Some(self.expression_contexts);
        let result = parse(self);
        self.block_brace_barred_at = previous;
        result
    }

    /// Fold one left-associative binary node.
    ///
    /// The fold charges the operator budget here so every tier that folds in a
    /// loop (`and`/`or`/comparison/bitwise/shift as well as additive and
    /// multiplicative) is bounded by the same counter, `crate::MAX_PARSE_OPERATORS`.
    /// `start` is the whole fold's first span, not the operator's span. Budget
    /// failure happens before allocating this node; child nodes already exist.
    pub(super) fn binary_expr(
        &mut self,
        start: Span,
        lhs: Expr,
        op: BinOp,
        rhs: Expr,
    ) -> Result<Expr, ParseError> {
        self.charge_fold(start)?;
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Binary(BinaryExpr {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            }),
            span,
        })
    }

    // PRECEDENCE TIERS
    //
    // From loose to tight: assignment tails, copy/sink suffixes, conditional, or,
    // and, equality/type tests, comparison, format, bitwise or/xor/and, shifts,
    // ranges, additive, multiplicative, coalesce, unary, postfix, primary. Range
    // bounds suppress postfix conversion so a following `↦` wraps the interval.

    /// Parse assignment expression (lowest precedence).
    ///
    /// The initial conditional and any copy/sink suffix form the target, followed
    /// by at most one assignment tail. Recursing on the value makes `a ← b ← c`
    /// and `a ↤ b ↞ c` right-associated. Conversion-directed assignments share
    /// the plain-assignment tier and may claim a unary-tight `⊥` default.
    /// An assignment default attaches to the nearest conversion assignment;
    /// call and postfix-conversion defaults are claimed at their own tiers.
    ///
    /// A `⊥` left over after a complete assignment follows neither a call
    /// (whose default the postfix tier claims) nor a conversion, so it gets a
    /// structured rejection rather than a leftover-token error.
    pub(crate) fn parse_assignment(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_assignment_open()?;
        if self.check(&TokenKind::UpTack) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultRequiresFailable));
        }
        Ok(expr)
    }

    /// Parse an assignment without the trailing-`⊥` rejection, so a conversion assignment tail
    /// can claim the `⊥` default that follows its value.
    pub(crate) fn parse_assignment_open(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let expr = self.parse_ternary()?;
        let expr = self.parse_copy_into(expr, start)?;
        self.parse_assignment_tail(expr, start)
    }

    /// Parse the `⇇` (U+21C7) copy-into suffix, tighter than assignment and
    /// looser than the conditional tier.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   transfer := ternary ('⇇' ternary)?
    /// ```
    ///
    /// WHY: `target ⇇ value` copies every value of `value` into the existing
    /// storage of `target`. The target is the complete expression already
    /// parsed (calls, conversions, and string-constructor applications
    /// finished inside `parse_ternary`'s postfix level); the value is a
    /// complete ternary so binary operators group into the value, not around
    /// the statement. The form is a statement, not a pipeline of results, so a
    /// second `⇇` is rejected here rather than parsed as a chain.
    ///
    /// The retired `⇜` (U+21DC) glyph is still lexed and means the same operator
    /// here: it reports `sink_into_glyph_retired` and parses on, so a file that
    /// still writes the old spelling recovers as if it had written `⇇`.
    pub(super) fn parse_copy_into(
        &mut self,
        target: Expr,
        start: Span,
    ) -> Result<Expr, ParseError> {
        if !self.check(&TokenKind::Transfer) && !self.check(&TokenKind::SinkInto) {
            return Ok(target);
        }
        if self.check(&TokenKind::SinkInto) {
            self.record_retired_sink_into_glyph();
        }

        let target = Box::new(target);
        self.advance();
        if !Self::can_start_expression(&self.peek().kind) {
            return Err(ParseError::from_id(
                DiagnosticId::CopyIntoValueExpected,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("operator", "⇇"));
        }
        let value = Box::new(self.parse_ternary()?);
        if self.check(&TokenKind::Transfer) || self.check(&TokenKind::SinkInto) {
            return Err(self.invalid_expression_error(DiagnosticId::CopyIntoChain));
        }

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::CopyInto(CopyIntoExpr { target, value }),
            span,
        })
    }

    /// Logical OR (`aut` only). Nullable defaulting `vel` is a tighter tier.
    pub(super) fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_and()?;

        while self.check_keyword_ident(TokenKind::Aut) {
            self.advance_keyword();
            let right = self.parse_and()?;
            left = self.binary_expr(start, left, BinOp::Or, right)?;
        }

        Ok(left)
    }

    /// Parse left-associative logical `et`, tighter than `aut` and looser than equality.
    pub(super) fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_equality()?;

        while self.check_keyword_ident(TokenKind::Et) {
            self.advance_keyword();
            let right = self.parse_equality()?;
            left = self.binary_expr(start, left, BinOp::And, right)?;
        }

        Ok(left)
    }

    /// Fold equality operators while preserving type tests as distinct syntax nodes.
    ///
    /// Comparison expressions are the value operands. `est` and `non est` instead
    /// consume a type through `parse_is_type_rhs`; this phase does not resolve it.
    /// A bare infix `non` without `est` is an error, as is the reversed `est non`.
    /// Retired inequality spelling records a diagnostic but still produces `NotEq`.
    pub(super) fn parse_equality(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_comparison()?;

        loop {
            // `==` / `!=` are ASCII look-alikes, not comparison tokens. Report
            // them at the operator and recover as the glyph they meant so one
            // mistake does not also displace the following block or operand.
            if self.eq_ascii_pair() {
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::ComparisonAsciiRetired,
                        ParseErrorKind::ExpressionInvalid,
                        self.current_span().merge(self.peek_at(1).span),
                    )
                    .with_arg("operator", "==")
                    .with_arg("glyph", "≡"),
                );
                self.advance();
                self.advance();
                let right = self.parse_comparison()?;
                left = self.binary_expr(start, left, BinOp::Eq, right)?;
                continue;
            }
            if self.bang_eq_ascii_pair() {
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::ComparisonAsciiRetired,
                        ParseErrorKind::ExpressionInvalid,
                        self.current_span().merge(self.peek_at(1).span),
                    )
                    .with_arg("operator", "!=")
                    .with_arg("glyph", "≢"),
                );
                self.advance();
                self.advance();
                let right = self.parse_comparison()?;
                left = self.binary_expr(start, left, BinOp::NotEq, right)?;
                continue;
            }
            let (op, used_type_glyph) = if self.check_keyword_id(radix_lexer::KeywordId::Non)
                && self.check_keyword_id_at(1, radix_lexer::KeywordId::Est)
                && self.retired_type_test_rhs_follows(1, 2)
            {
                let op_start = self.current_span();
                let non_word = self.current_ident_spelling();
                self.advance();
                let est_word = self.current_ident_spelling();
                let op_span = op_start.merge(self.current_span());
                self.advance();
                self.record_retired_type_test_word(op_span, format!("{non_word} {est_word}"), "⊭");
                (BinOp::IsNot, false)
            } else if self.check_keyword_id(radix_lexer::KeywordId::Est)
                && self.check_keyword_id_at(1, radix_lexer::KeywordId::Non)
                && self.retired_type_test_rhs_follows(1, 2)
            {
                let op_start = self.current_span();
                let est_word = self.current_ident_spelling();
                self.advance();
                let non_word = self.current_ident_spelling();
                let op_span = op_start.merge(self.current_span());
                self.advance();
                self.record_retired_type_test_word(op_span, format!("{est_word} {non_word}"), "⊭");
                (BinOp::IsNot, false)
            } else if self.check_keyword_id(radix_lexer::KeywordId::Est)
                && self.retired_type_test_rhs_follows(0, 1)
            {
                let op_start = self.current_span();
                let est_word = self.current_ident_spelling();
                self.advance();
                self.record_retired_type_test_word(op_start, est_word, "⊨");
                (BinOp::Is, false)
            } else {
                let (op, used_type_glyph) = match self.peek().kind {
                    TokenKind::EqEq => (BinOp::Eq, false),                 // ≡
                    TokenKind::ApproxEq => (BinOp::ApproxEq, false),       // ≅
                    TokenKind::ApproxNotEq => (BinOp::ApproxNotEq, false), // ≇
                    TokenKind::FuzzyEq => (BinOp::FuzzyEq, false),         // ≈
                    TokenKind::FuzzyNotEq => (BinOp::FuzzyNotEq, false),   // ≉
                    TokenKind::BangEq => (BinOp::NotEq, false),            // ≢
                    TokenKind::Satisfies => (BinOp::Is, true),             // ⊨
                    TokenKind::NotSatisfies => (BinOp::IsNot, true),       // ⊭
                    TokenKind::RetiredGlyph {
                        canonical: radix_lexer::CanonicalGlyphToken::BangEq,
                        id,
                    } => {
                        if !self.record_retired_glyph(radix_lexer::CanonicalGlyphToken::BangEq, id)
                        {
                            break;
                        }
                        (BinOp::NotEq, false)
                    }
                    _ => break,
                };
                self.advance();
                (op, used_type_glyph)
            };

            // `⊨`/`⊭` and legacy `est`/`non est` take a type, never a value operand.
            // Delegating directly to type grammar avoids changing classification based
            // on declarations visible here; name resolution diagnoses a value
            // name used where this type is required.
            let positive = matches!(op, BinOp::Is);
            if matches!(op, BinOp::Is | BinOp::IsNot) {
                self.charge_fold(start)?;
                let ty = self.parse_is_type_rhs()?;
                let span = start.merge(self.previous_span());
                let id = self.next_id();
                left = Expr {
                    id,
                    kind: ExprKind::TypeCheck(TypeCheckExpr {
                        positive,
                        used_glyph: used_type_glyph,
                        expr: Box::new(left),
                        ty,
                    }),
                    span,
                };
                continue;
            }

            let right = self.parse_comparison()?;
            left = self.binary_expr(start, left, op, right)?;
        }

        Ok(left)
    }

    /// Whether the cursor holds adjacent ASCII `!` and `=` tokens (`!=`).
    pub(super) fn bang_eq_ascii_pair(&self) -> bool {
        self.check(&TokenKind::Bang)
            && self.peek_at(1).kind == TokenKind::Eq
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Whether the cursor holds an adjacent ASCII arrow `<-` or `->`.
    pub(super) fn ascii_arrow_pair(&self, left: &TokenKind, right: &TokenKind) -> bool {
        self.peek().kind == *left
            && self.peek_at(1).kind == *right
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Report an ASCII arrow at its own span and recover as the value it introduced.
    pub(super) fn ascii_arrow_expression(
        &mut self,
        operator: &'static str,
        glyph: &'static str,
    ) -> Result<Expr, ParseError> {
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::AsciiOperatorRetired,
                ParseErrorKind::ExpressionInvalid,
                self.current_span().merge(self.peek_at(1).span),
            )
            .with_arg("operator", operator)
            .with_arg("glyph", glyph),
        );
        self.advance();
        self.advance();
        self.parse_expression()
    }

    /// Fold comparisons and membership with format-tier expressions as operands.
    ///
    /// ASCII angle comparisons and retired membership words are consumed for
    /// recovery while recording migration errors. Generic-call lookahead has
    /// already had its chance in the postfix tier before `<` reaches this loop.
    pub(super) fn parse_comparison(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_format()?;

        loop {
            let op = match self.peek().kind {
                // Canonical strict comparison is `Lt`/`Gt` (≺/≻); `<`/`>` are
                // generic delimiters only. An ASCII one in operator position is
                // still parsed as the comparison so recovery continues, but it
                // records `PARSE030 comparison_ascii_retired`.
                TokenKind::Lt => BinOp::Lt,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::LtAscii => {
                    self.record_retired_ascii_comparison("<", "≺");
                    BinOp::Lt
                }
                TokenKind::GtAscii => {
                    self.record_retired_ascii_comparison(">", "≻");
                    BinOp::Gt
                }
                TokenKind::LtEq => BinOp::LtEq,
                TokenKind::GtEq => BinOp::GtEq,
                TokenKind::RetiredGlyph {
                    canonical:
                        canonical @ (radix_lexer::CanonicalGlyphToken::LtEq
                        | radix_lexer::CanonicalGlyphToken::GtEq),
                    id,
                } => {
                    if !self.record_retired_glyph(canonical, id) {
                        break;
                    }
                    if canonical == radix_lexer::CanonicalGlyphToken::LtEq {
                        BinOp::LtEq
                    } else {
                        BinOp::GtEq
                    }
                }
                TokenKind::ElementOf => BinOp::Member,
                TokenKind::NotElementOf => BinOp::NotMember,
                TokenKind::ContainsMember => BinOp::Contains,
                TokenKind::NotContainsMember => BinOp::NotContains,
                TokenKind::Subset => BinOp::Subset,
                TokenKind::SubsetEq => BinOp::SubsetEq,
                TokenKind::Supset => BinOp::Supset,
                TokenKind::SupsetEq => BinOp::SupsetEq,
                TokenKind::SquareBelow => BinOp::SquareBelow,
                TokenKind::SquareBelowEq => BinOp::SquareBelowEq,
                TokenKind::SquareAbove => BinOp::SquareAbove,
                TokenKind::SquareAboveEq => BinOp::SquareAboveEq,
                _ if self.check_keyword_in_owner(KeywordOwner::RetiredMembership) => {
                    self.record_retired_membership_keyword();
                    BinOp::Member
                }
                _ => break,
            };
            self.advance();
            let right = self.parse_format()?;
            left = self.binary_expr(start, left, op, right)?;
        }

        Ok(left)
    }

    /// Record the migration diagnostic for an ASCII `<` / `>` in comparison
    /// position: `PARSE030 comparison_ascii_retired`, args `operator` (as
    /// written) and `glyph` (`≺` / `≻`).
    ///
    /// The caller still parses the operand as the comparison so recovery can
    /// continue beyond this site. Completed generic argument lists were consumed
    /// earlier and never reach this tier.
    pub(super) fn record_retired_ascii_comparison(&mut self, operator: &str, glyph: &str) {
        let span = self.current_span();
        // A speculative sub-parse that is re-run must not report the same operator twice.
        if self.has_error(span, DiagnosticId::ComparisonAsciiRetired) {
            return;
        }
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::ComparisonAsciiRetired,
                ParseErrorKind::ExpressionInvalid,
                span,
            )
            .with_arg("operator", operator)
            .with_arg("glyph", glyph),
        );
    }

    /// Record the migration diagnostic for the retired `⇜` (U+21DC) sink-into
    /// glyph sitting in operator position: `PARSE001 sink_into_glyph_retired`,
    /// args `glyph` (as written) and `replacement` (`⇇`).
    ///
    /// The caller still parses the operator as `⇇` so recovery can continue and
    /// the second `⇇` is the one into-operator for both the (value, target)
    /// pair and the sink-item pair. The diagnostic remains in the parser's error
    /// list even though a syntax node is returned.
    pub(super) fn record_retired_sink_into_glyph(&mut self) {
        let span = self.current_span();
        // A speculative sub-parse that is re-run must not report the same glyph twice.
        if self.has_error(span, DiagnosticId::SinkIntoGlyphRetired) {
            return;
        }
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::SinkIntoGlyphRetired,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("glyph", "⇜")
            .with_arg("replacement", "⇇"),
        );
    }

    /// Record the migration diagnostic for a retired membership word
    /// (`intra` / `inter` and every reader pack's spelling of them) sitting in
    /// operator position: `PARSE001 membership_keyword_retired`, args `keyword`
    /// (as written) and `glyph` (`∈`).
    ///
    /// The caller still parses the operand as `Member` so recovery can continue
    /// past the word. The diagnostic remains in the parser's error list even
    /// though a syntax node is returned. The words stay ordinary identifiers
    /// elsewhere; only this operator slot claims them.
    pub(super) fn record_retired_membership_keyword(&mut self) {
        let span = self.current_span();
        let keyword = match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        };
        // A speculative sub-parse that is re-run must not report the same word twice.
        if self.has_error(span, DiagnosticId::MembershipKeywordRetired) {
            return;
        }
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::MembershipKeywordRetired,
                ParseErrorKind::Expected,
                span,
            )
            .with_arg("keyword", keyword)
            .with_arg("glyph", "∈"),
        );
    }

    /// Parse the format tier.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   format := `bitwise_or` ['¶' STRING]
    /// ```
    ///
    /// `¶` is looser than arithmetic and tighter than comparison, so
    /// `a + b ¶ ".2"` groups as `(a + b) ¶ ".2"`. This phase requires a
    /// string literal and preserves its symbol and span; it does not validate
    /// the format contents. A second `¶` is rejected as `format_chained`.
    pub(super) fn parse_format(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let value = self.parse_bitwise_or()?;
        if !self.eat(&TokenKind::Pilcrow) {
            return Ok(value);
        }
        let spec_span = self.current_span();
        let TokenKind::String(spec) = self.peek().kind else {
            return Err(ParseError::from_id(
                DiagnosticId::FormatSpecNotLiteral,
                ParseErrorKind::ExpressionInvalid,
                spec_span,
            ));
        };
        self.advance();
        if self.check(&TokenKind::Pilcrow) {
            return Err(ParseError::from_id(
                DiagnosticId::FormatChained,
                ParseErrorKind::ExpressionInvalid,
                self.current_span(),
            ));
        }
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Format(FormatExpr {
                value: Box::new(value),
                spec,
                spec_span,
            }),
            span,
        })
    }

    /// Fold bitwise OR leftward over bitwise-XOR operands, tighter than the format tier.
    pub(super) fn parse_bitwise_or(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_bitwise_xor()?;

        while self.check(&TokenKind::BitwiseOr) {
            self.advance();
            let right = self.parse_bitwise_xor()?;
            left = self.binary_expr(start, left, BinOp::BitOr, right)?;
        }

        Ok(left)
    }

    /// Fold bitwise XOR leftward, between bitwise OR and bitwise AND.
    pub(super) fn parse_bitwise_xor(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_bitwise_and()?;

        while self.check(&TokenKind::BitwiseXor) {
            self.advance();
            let right = self.parse_bitwise_and()?;
            left = self.binary_expr(start, left, BinOp::BitXor, right)?;
        }

        Ok(left)
    }

    /// Fold bitwise AND leftward over shift/range operands.
    pub(super) fn parse_bitwise_and(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_shift()?;

        while self.check(&TokenKind::BitwiseAnd) {
            self.advance();
            let right = self.parse_shift()?;
            left = self.binary_expr(start, left, BinOp::BitAnd, right)?;
        }

        Ok(left)
    }

    /// Fold both shift directions leftward over complete range/conversion operands.
    pub(super) fn parse_shift(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_range_with_conversion()?;

        loop {
            let op = if self.check(&TokenKind::BitwiseShl) {
                self.advance();
                BinOp::Shl
            } else if self.check(&TokenKind::BitwiseShr) {
                self.advance();
                BinOp::Shr
            } else {
                break;
            };

            let right = self.parse_range_with_conversion()?;
            left = self.binary_expr(start, left, op, right)?;
        }

        Ok(left)
    }

    /// Consume the implied zero-start range word at the cursor, if any:
    /// `ante` (`exclusive`) or `usque` (`inclusive`).
    pub(crate) fn parse_implied_range_kind(&mut self) -> Option<RangeKind> {
        if self.check_keyword_ident(TokenKind::Ante) {
            self.advance_keyword();
            Some(RangeKind::Exclusive)
        } else if self.check_keyword_ident(TokenKind::Usque) {
            self.advance_keyword();
            Some(RangeKind::Inclusive)
        } else {
            None
        }
    }

    /// One integer-zero literal carrying `span`, as the implied range starts it.
    pub(crate) fn zero_literal_at(&mut self, span: Span) -> Expr {
        Expr {
            id: self.next_id(),
            kind: ExprKind::Literal(Literal::Int(0)),
            span,
        }
    }

    /// Parse one range bound at the tight (unary) or full additive tier.
    pub(crate) fn parse_range_bound_or_unary(&mut self, tight: bool) -> Result<Expr, ParseError> {
        if tight {
            self.parse_unary_inner()
        } else {
            self.parse_range_bound()
        }
    }

    /// Parse a bound or one explicit two-bound interval with an optional `per` step.
    ///
    /// Both bounds and the step use the additive tier with postfix conversions
    /// suppressed. `step: None` records that no step was authored, not a numeric
    /// step chosen here. Without a range operator, returns the first bound unchanged;
    /// open-ended intervals are not handled by this production.
    pub(super) fn parse_range(&mut self) -> Result<Expr, ParseError> {
        let left = self.parse_range_bound()?;
        let kind = self.parse_range_kind();
        self.parse_range_tail(left, kind, false, false)
    }

    /// Parse an unbounded zero-start loop head `∞ [per <step>]`.
    ///
    /// GRAMMAR: `unbounded_range := '∞' ('per' additive_expr)?`.
    /// Lowers to the same `Intervallum` shape as `0 ‥ ∞` with `implied_start: true`
    /// so `radix-hir-faber` preserves `for ∞` verbatim.
    pub(crate) fn parse_unbounded_range(&mut self, tight: bool) -> Result<Expr, ParseError> {
        let inf_span = self.current_span();
        if !self.eat(&TokenKind::Infinity) {
            return Err(self.expected_expression_error(DiagnosticId::RangeStartRequired));
        }
        let zero_span = Span::new(inf_span.start, inf_span.start);
        let zero = self.zero_literal_at(zero_span);
        let end = Expr {
            id: self.next_id(),
            kind: ExprKind::Literal(Literal::Infinity),
            span: inf_span,
        };
        let step = if self.eat_keyword_ident(TokenKind::Per) {
            Some(Box::new(self.parse_range_bound_or_unary(tight)?))
        } else {
            None
        };
        let span = inf_span.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Range(RangeExpr {
                start: Box::new(zero),
                implied_start: true,
                descending: false,
                end: Box::new(end),
                step,
                kind: RangeKind::Exclusive,
            }),
            span,
        })
    }

    /// Recognize syntactic `∞` or `-∞` range bounds.
    pub(crate) fn is_infinity_bound(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Literal(Literal::Infinity) => true,
            ExprKind::Unary(unary) => {
                matches!(unary.op, UnOp::Neg)
                    && matches!(unary.operand.kind, ExprKind::Literal(Literal::Infinity))
            }
            _ => false,
        }
    }

    /// Parse the shared endpoint and optional-step tail for a range.
    pub(crate) fn parse_range_tail(
        &mut self,
        left: Expr,
        kind: Option<RangeKind>,
        tight: bool,
        implied_start: bool,
    ) -> Result<Expr, ParseError> {
        let Some(kind) = kind else {
            return Ok(left);
        };
        let end = Box::new(self.parse_range_bound_or_unary(tight)?);
        let step = if self.eat_keyword_ident(TokenKind::Per) {
            Some(Box::new(self.parse_range_bound_or_unary(tight)?))
        } else {
            None
        };
        let span = left.span.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Range(RangeExpr {
                start: Box::new(left),
                implied_start,
                descending: false,
                end,
                step,
                kind,
            }),
            span,
        })
    }

    /// Parse a range/bound expression, then fold any conversion suffixes leftward.
    ///
    /// Deferring `↦` until after `parse_range` lets it apply to the whole interval
    /// rather than only the high bound. Chained conversions keep their order.
    ///
    /// The fold sits above the range tier, so a binary operator after a
    /// conversion has no tier left to bind it: `x ↦ float / y` would otherwise
    /// die downstream as `call_arguments_end` or a bare `expected_expression`.
    /// Refuse here by name, with the parenthesized spelling.
    pub(super) fn parse_range_with_conversion(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_range()?;
        let start = expr.span;
        let mut folded = false;
        while self.at_conversion_postfix() {
            // This path bypasses the inner postfix loop's budget charge.
            if self.check(&TokenKind::ConversioShaped) {
                self.charge_fold(start)?;
            }
            expr = self.parse_conversion_postfix(expr, start)?;
            folded = true;
        }
        if folded && self.peek_binary_operator().is_some() {
            let span = self.current_span();
            return Err(ParseError::from_id(
                DiagnosticId::ConversionBeforeBinaryOperator,
                ParseErrorKind::ExpressionInvalid,
                span,
            ));
        }
        Ok(expr)
    }

    pub(super) fn at_conversion_postfix(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Conversio | TokenKind::ConversioShaped
        )
    }

    /// The operator token of a tier already closed inside the range bound
    /// (multiplicative and additive), which therefore cannot bind after the
    /// fold. Comparison, bitwise, and shift tiers sit above this fold and
    /// legitimately consume their operators here (`(x ↦ i32) ≻ 0` parses);
    /// another conversion is the fold's own continuation.
    pub(super) fn peek_binary_operator(&self) -> Option<()> {
        if self.conversion_postfix_enabled && self.at_conversion_postfix() {
            return None;
        }
        match self.peek().kind {
            TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Obelus
            | TokenKind::Percent
            | TokenKind::MiddleDot
            | TokenKind::RetiredGlyph {
                canonical: radix_lexer::CanonicalGlyphToken::MiddleDot,
                ..
            }
            | TokenKind::Cross
            | TokenKind::CircledTimes
            | TokenKind::CircledDot
            | TokenKind::CircledDivide
            | TokenKind::Plus
            | TokenKind::Minus => Some(()),
            _ => None,
        }
    }

    /// Parse an additive range bound without allowing its own postfix conversion.
    ///
    /// This makes `0‥10 ↦ T` convert the interval. The previous conversion flag
    /// is restored on success or failure; a nested parenthesized expression may
    /// enable conversion again through its own `parse_expression` context.
    pub(super) fn parse_range_bound(&mut self) -> Result<Expr, ParseError> {
        let previous = self.conversion_postfix_enabled;
        self.conversion_postfix_enabled = false;
        let result = self.parse_additive_inner();
        self.conversion_postfix_enabled = previous;
        result
    }

    /// Parse additive arithmetic and infix extrema at one left-associative tier.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   additive := multiplicative (('+' | '-' | '⊔' | '⊓') multiplicative)*
    /// ```
    ///
    /// WHY: `⊔` and `⊓` are pure arithmetic extrema, not multiplicative
    /// operators. Keeping them in this loop makes `a ⊔ b ⊓ c` left-nested and
    /// preserves distinct operator identities for semantic lowering.
    pub(super) fn parse_additive_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_multiplicative_inner()?;

        loop {
            if self.compound_assign_pair().is_some() {
                break;
            }
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                TokenKind::Maximum => BinOp::Maximum,
                TokenKind::Minimum => BinOp::Minimum,
                TokenKind::RetiredGlyph {
                    canonical:
                        canonical @ (radix_lexer::CanonicalGlyphToken::Maximum
                        | radix_lexer::CanonicalGlyphToken::Minimum),
                    id,
                } => {
                    if !self.record_retired_glyph(canonical, id) {
                        break;
                    }
                    if canonical == radix_lexer::CanonicalGlyphToken::Maximum {
                        BinOp::Maximum
                    } else {
                        BinOp::Minimum
                    }
                }
                _ => break,
            };
            self.advance();
            let right = self.parse_multiplicative_inner()?;
            left = self.binary_expr(start, left, op, right)?;
        }

        Ok(left)
    }

    /// Multiplicative over local nullable defaulting (`vel` word or `⁇` glyph).
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   multiplicative := coalesce (product-op coalesce)*
    ///   product-op := '*' | '/' | '%' | '÷' | '⋅' | retired '·' | '×' | '⊗' | '⊙' | '⊘'
    ///   coalesce       := unary ((`vel` | `⁇`) `singula`? vel_rhs)*
    ///   `vel_rhs`        := unary (`range_op` unary (`per` unary)?)?
    /// ```
    ///
    /// Coalescing is local nullable elimination: tighter than `+` and `*`, so
    /// `prefix + item ⁇ ""` and `scale * factor vel 1` both default only the
    /// adjacent term. The coalesce `RHS` may complete an interval constructor
    /// (`0‥0`) so fallback ranges are not split as `(x ⁇ 0)‥0`.
    pub(super) fn parse_multiplicative_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_coalesce_inner()?;

        loop {
            if self.compound_assign_pair().is_some() {
                break;
            }
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::Obelus => BinOp::TrueDiv,
                TokenKind::Percent => BinOp::Mod,
                TokenKind::MiddleDot => BinOp::Dot,
                TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::MiddleDot,
                    id,
                } => {
                    if !self.record_retired_glyph(radix_lexer::CanonicalGlyphToken::MiddleDot, id) {
                        break;
                    }
                    BinOp::Dot
                }
                TokenKind::Cross => BinOp::Cross,
                TokenKind::CircledTimes => BinOp::TensorProduct,
                TokenKind::CircledDot => BinOp::Hadamard,
                TokenKind::CircledDivide => BinOp::HadamardDiv,
                _ => break,
            };
            self.advance();
            let right = self.parse_coalesce_inner()?;
            let binary = self.binary_expr(start, left, op, right)?;
            left = self.reassociate_gradient_selection(binary);
        }

        Ok(left)
    }

    /// Move a gradient on a multiplicative right operand outside the binary node.
    ///
    /// This makes `a ⋅ b ⊺ ∇ [x]` select `(a ⋅ b ⊺)`, not only `b ⊺`. The check
    /// applies to every operator in the multiplicative loop, without inspecting
    /// types or requiring a transpose. Other right-operand shapes are unchanged.
    /// The binary keeps its ID; the replacement gradient receives a fresh ID
    /// and retains selector order. The suffix parser still owns the brackets.
    pub(super) fn reassociate_gradient_selection(&mut self, expr: Expr) -> Expr {
        let Expr {
            id,
            kind: ExprKind::Binary(BinaryExpr { op, lhs, rhs }),
            span,
        } = expr
        else {
            return expr;
        };
        let ExprKind::Gradient(gradient) = rhs.kind else {
            return Expr {
                id,
                kind: ExprKind::Binary(BinaryExpr { op, lhs, rhs }),
                span,
            };
        };
        let call_span = gradient.call.span;
        let inner = Expr {
            id,
            kind: ExprKind::Binary(BinaryExpr {
                op,
                lhs,
                rhs: gradient.call,
            }),
            span: span.merge(call_span),
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Gradient(GradientExpr {
                call: Box::new(inner),
                selectors: gradient.selectors,
            }),
            span,
        }
    }

    /// Local nullable elimination (`vel` word or `⁇` glyph). Left-associative:
    /// `a vel b vel c` and `a ⁇ b ⁇ c`.
    pub(super) fn parse_coalesce_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut left = self.parse_unary_inner()?;

        loop {
            // `vel singula v` reaches one level in: each none cell becomes `v`.
            // The `⁇` glyph shares the tier and keeps its authored form in the AST.
            let op = if self.check_keyword_ident(TokenKind::Vel) {
                self.advance();
                if self.is_keyword_key(radix_lexer::KeywordId::Singula) {
                    self.advance();
                    BinOp::CoalesceEach
                } else {
                    BinOp::Coalesce
                }
            } else if self.check(&TokenKind::Coalesce) {
                self.advance();
                if self.is_keyword_key(radix_lexer::KeywordId::Singula) {
                    self.advance();
                    BinOp::CoalesceEachGlyph
                } else {
                    BinOp::CoalesceGlyph
                }
            } else {
                break;
            };
            let right = self.parse_or_rhs()?;
            left = self.binary_expr(start, left, op, right)?;
        }

        Ok(left)
    }

    /// `RHS` of the coalesce tier (`vel` / `⁇`), and a reduction's source: a unary value,
    /// or an interval constructor `lo‥hi` / `lo…hi`.
    ///
    /// Interval bounds stay unary-tight so broad bound expressions require
    /// parentheses: `maybeRange ⁇ (lo + 1‥hi - 1)`.
    pub(super) fn parse_or_rhs(&mut self) -> Result<Expr, ParseError> {
        let left = self.parse_unary_inner()?;
        let kind = self.parse_range_kind();
        self.parse_range_tail(left, kind, true, false)
    }

    /// Parse unary prefix operators.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   unary := unary-op unary | postfix
    ///   unary-op := '-' | '∼' | '¬' | `non` | '√' | '∛' | '∜' | math-word
    /// ```
    ///
    /// A math word (`sin`, `atanh`, …) is a prefix only under the rule of
    /// [`Self::math_prefix_word`]; anywhere else it is an ordinary identifier.
    ///
    /// EDGE: `finge` is a unary-position variant constructor, not a prefix operator.
    pub(super) fn parse_unary_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();

        self.reject_retired_literal_prefix_predicate()?;

        if self.ascii_arrow_pair(&TokenKind::Minus, &TokenKind::GtAscii) {
            return self.ascii_arrow_expression("->", "→");
        }

        if self.check(&TokenKind::Bang) {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::AsciiOperatorRetired,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                )
                .with_arg("operator", "!")
                .with_arg("glyph", "¬"),
            );
            self.advance();
            let operand = Box::new(self.parse_unary_inner()?);
            let span = start.merge(self.previous_span());
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Unary(UnaryExpr {
                    op: UnOp::NotGlyph,
                    operand,
                }),
                span,
            });
        }

        if self.retired_prefix_not_operand_follows() {
            let operator = match self.peek().kind {
                TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
                _ => radix_lexer::KeywordId::Non.canonical_key().to_owned(),
            };
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::PrefixNotRetired,
                    ParseErrorKind::ExpressionInvalid,
                    start,
                )
                .with_arg("operator", operator),
            );
            self.advance();
            let operand = Box::new(self.nested(
                ParseErrorKind::ExpressionInvalid,
                start,
                super::Parser::parse_unary_inner,
            )?);
            let span = start.merge(self.previous_span());
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Unary(UnaryExpr {
                    op: UnOp::NotGlyph,
                    operand,
                }),
                span,
            });
        }

        let op = match self.peek().kind {
            _ if let Some(key) = self.math_prefix_word() => Some(UnOp::MathWord(key)),
            TokenKind::Minus => Some(UnOp::Neg),
            TokenKind::BitwiseNot => Some(UnOp::BitNot),
            TokenKind::LogicalNot => Some(UnOp::NotGlyph),
            TokenKind::RadicalSqrt => Some(UnOp::RadicalSqrt),
            TokenKind::RadicalCbrt => Some(UnOp::RadicalCbrt),
            TokenKind::RadicalFourth => Some(UnOp::RadicalFourth),
            _ => None,
        };

        if let Some(op) = op {
            self.advance();
            // A prefix chain nests one `unary` level per operator and never
            // re-enters `parse_expression`, so the depth budget is charged at
            // this recursion rather than at the function entry — the same shape
            // as conditional-else and right-associative assignment recursion.
            let operand = Box::new(self.nested(
                ParseErrorKind::ExpressionInvalid,
                start,
                super::Parser::parse_unary_inner,
            )?);
            let span = start.merge(self.previous_span());
            let id = self.next_id();
            return Ok(Expr {
                id,
                kind: ExprKind::Unary(UnaryExpr { op, operand }),
                span,
            });
        }

        if self.check_keyword_ident(TokenKind::Finge) {
            return self.parse_variant_expr();
        }

        if matches!(self.peek().kind, TokenKind::FloorOpen | TokenKind::CeilOpen) {
            return self.parse_rounding_glyph();
        }

        self.reject_math_word_tight_minus();

        self.parse_postfix_inner()
    }

    pub(super) fn check_keyword_id(&self, id: radix_lexer::KeywordId) -> bool {
        self.check_keyword_id_at(0, id)
    }

    pub(super) fn check_keyword_id_at(&self, offset: usize, id: radix_lexer::KeywordId) -> bool {
        matches!(
            self.peek_at(offset).kind,
            TokenKind::Ident(sym) if self.keyword_claim_key(sym) == Some(id.canonical_key())
        )
    }

    pub(super) fn current_ident_spelling(&self) -> String {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        }
    }

    pub(super) fn same_line_between_offsets(
        &self,
        left_offset: usize,
        right_offset: usize,
    ) -> bool {
        let base_slot = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let Some(&left_idx) = self.non_trivia_indices.get(base_slot + left_offset) else {
            return false;
        };
        let Some(&right_idx) = self.non_trivia_indices.get(base_slot + right_offset) else {
            return false;
        };
        !self.tokens[left_idx + 1..right_idx]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    pub(super) fn retired_type_test_ident_starts_type(&self, sym: Symbol) -> bool {
        match self.keyword_claim_key(sym).and_then(lookup_keyword_spec) {
            Some(spec) => matches!(
                spec.scope,
                KeywordScope::Contextual(owners)
                    if owners.iter().any(|owner| matches!(
                        owner,
                        KeywordOwner::TypeName
                            | KeywordOwner::TypeParameter
                            | KeywordOwner::Literal
                    ))
            ),
            None => true,
        }
    }

    /// Whether the token at `rhs_offset` (following the retired type-test word
    /// at `op_offset`) looks like a type-test RHS (including function types
    /// `(T) → R`) rather than an ordinary identifier statement (`foo()\nis\nbar()`),
    /// call (`is(2)`, `is (a, b)`), or assignment (`is ← 1`).
    ///
    /// Outside parenthesized expressions, line breaks remain statement
    /// boundaries; inside `(...)`, line breaks continue the expression so
    /// multiline legacy tests like `if (x is\n int)` still receive `E1886`.
    pub(super) fn retired_type_test_rhs_follows(
        &self,
        op_offset: usize,
        rhs_offset: usize,
    ) -> bool {
        if self.paren_expr_depth == 0 {
            if self.raw_newline_before_next_word() {
                return false;
            }
            if op_offset > 0 && !self.same_line_between_offsets(0, op_offset) {
                return false;
            }
            if !self.same_line_between_offsets(op_offset, rhs_offset) {
                return false;
            }
        }
        let op_tok = self.peek_at(op_offset);
        let rhs_tok = self.peek_at(rhs_offset);
        if rhs_tok.span.start <= op_tok.span.end {
            return false;
        }
        match rhs_tok.kind {
            TokenKind::Ident(sym) => {
                if matches!(self.peek_at(rhs_offset + 1).kind, TokenKind::LParen) {
                    return false;
                }
                self.retired_type_test_ident_starts_type(sym)
            }
            TokenKind::LParen => {
                // Only function types `(params) → ret` start with `(` in Faber
                // type grammar; requiring `→` after the matching `)` avoids
                // claiming ordinary calls like `is(2)` or `is (a, b)`.
                let mut depth = 0usize;
                for offset in rhs_offset..rhs_offset + 64 {
                    match self.peek_at(offset).kind {
                        TokenKind::LParen => depth += 1,
                        TokenKind::RParen => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return matches!(self.peek_at(offset + 1).kind, TokenKind::Arrow);
                            }
                        }
                        TokenKind::Eof => return false,
                        _ => {}
                    }
                }
                false
            }
            _ => false,
        }
    }

    pub(super) fn record_retired_type_test_word(
        &mut self,
        span: Span,
        operator: String,
        glyph: &'static str,
    ) {
        if self.has_error(span, DiagnosticId::TypeTestWordRetired) {
            return;
        }
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::TypeTestWordRetired,
                ParseErrorKind::ExpressionInvalid,
                span,
            )
            .with_arg("operator", operator)
            .with_arg("glyph", glyph),
        );
    }

    /// Whether a retired prefix-negation word (`not` / `non`) is immediately
    /// followed on the same line by an unmistakable operand token (not a call
    /// `(`, index `[`, member `.`, block `{`, binary operator, or infix `not is`).
    ///
    /// Keeps `not` / `non` completely free as ordinary identifiers (`let int not ← 1;
    /// not + 1`, `return not`, `fn not(int x) → int ∴ x; not(1)`, `not ⊭ string`) while
    /// pointing prefix-style `not flag` / `non verum` cleanly to `¬`.
    pub(super) fn retired_prefix_not_operand_follows(&self) -> bool {
        if !self.check_keyword_id(radix_lexer::KeywordId::Non) {
            return false;
        }
        let current = self.peek();
        let next = self.peek_at(1);
        if next.span.start <= current.span.end || !self.operand_starts_same_line() {
            return false;
        }
        match next.kind {
            TokenKind::Ident(next_sym) => match self
                .keyword_claim_key(next_sym)
                .and_then(lookup_keyword_spec)
            {
                Some(spec) => {
                    spec.id == radix_lexer::KeywordId::Ego
                        || matches!(
                            spec.scope,
                            KeywordScope::Contextual(owners)
                                if owners.contains(&KeywordOwner::Literal)
                        )
                }
                None => true,
            },
            TokenKind::Integer(_)
            | TokenKind::BigInteger(_)
            | TokenKind::Infinity
            | TokenKind::FloatText { .. }
            | TokenKind::String(_)
            | TokenKind::MathAtom(_)
            | TokenKind::LogicalNot
            | TokenKind::BitwiseNot
            | TokenKind::RadicalSqrt
            | TokenKind::RadicalCbrt
            | TokenKind::RadicalFourth
            | TokenKind::FloorOpen
            | TokenKind::CeilOpen => true,
            _ => false,
        }
    }

    /// Reject `<math_word> -<adjacent-operand>` (e.g., `sin -x`).
    ///
    /// A prefix math word is never reserved, so `sin - x` remains binary
    /// subtraction for a binding named `sin` while `sin(-x)` / `sin (-x)` is
    /// the math prefix. Writing `sin -x` (whitespace before `-`, none after
    /// `-`) visually collides with unary negation of the math operand and would
    /// silently evaluate subtraction when `sin` is bound; fail closed and point
    /// the author to the unambiguous spellings.
    pub(super) fn reject_math_word_tight_minus(&mut self) {
        let current = self.peek();
        let TokenKind::Ident(sym) = current.kind else {
            return;
        };
        let word = self.interner.resolve(sym);
        if !self.reader_math_prefix_keys.contains_key(word) {
            return;
        }
        let next = self.peek_at(1);
        if next.kind != TokenKind::Minus
            || next.span.start <= current.span.end
            || !self.operand_starts_same_line()
        {
            return;
        }
        let after = self.peek_at(2);
        if after.span.start > next.span.end {
            return;
        }
        let starts_operand = match after.kind {
            TokenKind::Ident(after_sym) => self
                .keyword_claim_key(after_sym)
                .and_then(lookup_keyword_spec)
                .is_none(),
            ref kind => Self::token_starts_operand_only(kind),
        };
        if !starts_operand {
            return;
        }
        let span = current.span.merge(after.span);
        let word = word.to_owned();
        if !self.has_error(span, DiagnosticId::MathWordTightMinus) {
            self.errors.push(
                ParseError::from_id(
                    DiagnosticId::MathWordTightMinus,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                )
                .with_arg("issue", "math_word_tight_minus")
                .with_arg("word", word),
            );
        }
    }

    /// The canonical key when the current word is a math prefix word (`sin x`).
    ///
    /// GRAMMAR: a reader spelling of one of `radix_lexer::MATH_PREFIX_KEYS`
    /// is a prefix operator only when (1) it stands in this unary slot,
    /// (2) whitespace separates it from what follows, except before `(`:
    /// horizontal spacing before `(` never changes meaning, so `sin(x)`,
    /// `sin (x)` and `sin x` are the same prefix, (3) the next token on the same line can only start an operand: a
    /// non-keyword identifier, a number, a math atom (`π`), `(`, a radical or
    /// a rounding opener.
    /// A token that could also be a binary operator (`-`, `+`) never counts,
    /// so `sin - x` stays subtraction for a binding named `sin` and the math
    /// form is `sin(-x)` / `sin (-x)`; the ambiguous tight form `sin -x` is
    /// rejected with `E1831` (`MathWordTightMinus`). The word is never reserved;
    /// when a binding with the same spelling is in scope, the prefix form
    /// (including `sin(x)`) is refused. Operand uses resolve to the binding.
    pub(super) fn math_prefix_word(&self) -> Option<&'static str> {
        let current = self.peek();
        let TokenKind::Ident(sym) = current.kind else {
            return None;
        };
        let key = *self
            .reader_math_prefix_keys
            .get(self.interner.resolve(sym))?;
        let next = self.peek_at(1);
        let adjacent = next.span.start <= current.span.end;
        if (adjacent && next.kind != TokenKind::LParen) || !self.operand_starts_same_line() {
            return None;
        }
        let operand_only = match next.kind {
            TokenKind::Ident(next_sym) => self
                .keyword_claim_key(next_sym)
                .and_then(lookup_keyword_spec)
                .is_none(),
            ref kind => Self::token_starts_operand_only(kind),
        };
        operand_only.then_some(key)
    }

    /// Whether a token can only begin an operand, not continue an identifier expression.
    ///
    /// WHY: tokens that are also binary operators (`-`, `+`) do not establish prefix intent.
    pub(super) fn token_starts_operand_only(kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Integer(_)
                | TokenKind::BigInteger(_)
                | TokenKind::Infinity
                | TokenKind::FloatText { .. }
                | TokenKind::MathAtom(_)
                | TokenKind::LParen
                | TokenKind::RadicalSqrt
                | TokenKind::RadicalCbrt
                | TokenKind::RadicalFourth
                | TokenKind::FloorOpen
                | TokenKind::CeilOpen
        )
    }

    /// Whether an identifier is a prefix operand rather than a keyword-owned structure.
    pub(super) fn ident_starts_prefix_operand(&self, symbol: Symbol) -> bool {
        match self.keyword_claim_key(symbol).and_then(lookup_keyword_spec) {
            Some(spec) => matches!(
                spec.scope,
                KeywordScope::Contextual(owners)
                    if owners.iter().any(|owner| matches!(
                        owner,
                        KeywordOwner::Constructor
                            | KeywordOwner::BuiltinCall
                            | KeywordOwner::Literal
                            | KeywordOwner::ExpressionIntroducer
                    ))
            ),
            None => true,
        }
    }

    /// Whether a range word in expression-primary position unmistakably starts an implied range.
    ///
    /// GRAMMAR: `implied_range` is admitted only in an `itera_clause` and
    /// `space_axis_domain`; expression position must refuse its range-word
    /// spelling rather than silently construct a range value.
    /// EDGE: require whitespace and an operand-only token so calls, indexes and binary operators
    /// continue to parse as identifier expressions; keyword-owned statement words are not values.
    pub(super) fn range_word_starts_implied_range(&self) -> bool {
        let current = self.peek();
        if !(self.check_keyword_ident(TokenKind::Ante)
            || self.check_keyword_ident(TokenKind::Usque))
        {
            return false;
        }
        let next = self.peek_at(1);
        if next.span.start <= current.span.end || !self.operand_starts_same_line() {
            return false;
        }
        match next.kind {
            TokenKind::Ident(symbol) => self.ident_starts_prefix_operand(symbol),
            ref kind => Self::token_starts_operand_only(kind),
        }
    }

    /// Parse the paired rounding delimiters.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   rounding := '⌊' expression '⌋'   floor
    ///             | '⌈' expression '⌉'   ceiling
    ///             | '⌊' expression '⌉'   nearest (ties to the even neighbour)
    /// ```
    ///
    /// `⌈x⌋` is a named error (`PARSE030 ceiling_floor_delimiters`) that
    /// points at `⌊x⌉`; a nearest-rounding node is still built so recovery can
    /// continue beyond this site.
    pub(super) fn parse_rounding_glyph(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let open = self.peek().kind.clone();
        self.advance();
        let operand = Box::new(self.parse_expression()?);
        let close_span = self.current_span();
        let op = match (&open, &self.peek().kind) {
            (TokenKind::FloorOpen, TokenKind::FloorClose) => UnOp::Floor,
            (TokenKind::CeilOpen, TokenKind::CeilClose) => UnOp::Ceil,
            (TokenKind::FloorOpen, TokenKind::CeilClose) => UnOp::Nearest,
            (TokenKind::CeilOpen, TokenKind::FloorClose) => {
                self.errors.push(
                    ParseError::from_id(
                        DiagnosticId::CeilingFloorDelimiters,
                        ParseErrorKind::ExpressionInvalid,
                        start.merge(close_span),
                    )
                    .with_arg("replacement", "⌊x⌉"),
                );
                UnOp::Nearest
            }
            _ => {
                return Err(ParseError::from_id(
                    DiagnosticId::UnterminatedGroup,
                    ParseErrorKind::UnterminatedGroup,
                    start,
                ));
            }
        };
        self.advance();
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Unary(UnaryExpr { op, operand }),
            span,
        })
    }

    /// Coarse token-shape test for required operands and migration lookahead.
    ///
    /// An identifier is always a candidate here: contextual keyword ownership is
    /// not checked, and `true` does not guarantee a successful parse. This is not
    /// a complete grammar recognizer and must not replace `parse_expression`.
    pub(crate) fn can_start_expression(kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Ident(_)
                | TokenKind::Underscore(_)
                | TokenKind::Integer(_)
                | TokenKind::BigInteger(_)
                | TokenKind::Infinity
                | TokenKind::FloatText { .. }
                | TokenKind::MathAtom(_)
                | TokenKind::String(_)
                | TokenKind::AsciiString(_)
                | TokenKind::BacktickString(_)
                | TokenKind::BytesString(_)
                | TokenKind::RegexString(_)
                | TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::LBrace
                | TokenKind::Solum
                | TokenKind::Minus
                | TokenKind::BitwiseNot
                | TokenKind::LogicalNot
                | TokenKind::RadicalSqrt
                | TokenKind::RadicalCbrt
                | TokenKind::RadicalFourth
                | TokenKind::FloorOpen
                | TokenKind::CeilOpen
                | TokenKind::Nulla
                | TokenKind::Tacet
                | TokenKind::Cede
        )
    }

    /// Exclude braces from the coarse start test for retired prefix predicates.
    ///
    /// A brace may start a following block, so it is not enough evidence that a
    /// literal was used as a retired prefix rather than as a complete value.
    pub(super) fn can_start_prefix_operand(kind: &TokenKind) -> bool {
        Self::can_start_expression(kind) && !matches!(kind, TokenKind::LBrace)
    }

    /// Parse a statement-boundary promise without treating an operator on the
    /// awaited result as part of the promise.
    pub(crate) fn parse_await_promise(&mut self) -> Result<Expr, ParseError> {
        let span = self.previous_span();
        let future = self.parse_expression()?;
        if matches!(
            future.kind,
            ExprKind::Binary(_)
                | ExprKind::Ternary(_)
                | ExprKind::Assign(_)
                | ExprKind::Ascribe(_)
                | ExprKind::Conversion(_)
                | ExprKind::ShapedConversion(_)
                | ExprKind::CopyInto(_)
                | ExprKind::Range(_)
                | ExprKind::TypeCheck(_)
        ) {
            return Err(ParseError::from_id(
                DiagnosticId::AwaitRequiresStatementBoundary,
                ParseErrorKind::ExpressionInvalid,
                span,
            ));
        }
        Ok(future)
    }

    /// Refuse a nested `exspecta` (en `await`) reached by the expression parser.
    ///
    /// Operator ruling 2026-12-04: await is a statement-boundary keyword, never a
    /// sub-expression operator, so `g(exspecta f())`, `si exspecta f()`,
    /// `(exspecta f()).run()`, and `exspecta f() + 1`-shaped operands are refused by
    /// name with the bind-or-lift instruction. The word remains an ordinary
    /// identifier where a normal expression continues or ends it: an adjacent call
    /// `exspecta(x)`, a member `exspecta.f`, an adjacent index `exspecta[i]`, a lone
    /// `exspecta` operand, or the same word continued on a following line. A spaced
    /// parenthesis or bracket starts an await operand; a spaced brace does so only
    /// when a quoted key and colon identify a JSON object, not a following block.
    /// This lookahead consumes nothing.
    pub(crate) fn nested_await_refusal(&self) -> Option<ParseError> {
        if !self.check_keyword_ident(TokenKind::Exspecta) {
            return None;
        }
        let next = &self.peek_at(1).kind;
        // An adjacent call, member, index, or construction continues a normal
        // identifier expression. A spaced parenthesis or bracket starts an operand.
        let spaced_parenthesis =
            *next == TokenKind::LParen && self.peek_at(1).span.start > self.peek().span.end;
        let spaced_bracket =
            *next == TokenKind::LBracket && self.peek_at(1).span.start > self.peek().span.end;
        // A brace after a condition can open its body, so do not treat every
        // spaced brace as an operand. A quoted key followed by ':' unambiguously
        // starts a JSON object instead of a statement block.
        let json_object = *next == TokenKind::LBrace
            && self.peek_at(1).span.start > self.peek().span.end
            && matches!(self.peek_at(2).kind, TokenKind::String(_))
            && self.peek_at(3).kind == TokenKind::Colon;
        let starts_operand = spaced_parenthesis
            || spaced_bracket
            || json_object
            || (Self::can_start_expression(next)
                && !matches!(
                    next,
                    TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace
                ));
        if !starts_operand || !self.operand_starts_same_line() {
            return None;
        }
        Some(ParseError::from_id(
            DiagnosticId::AwaitRequiresStatementBoundary,
            ParseErrorKind::ExpressionInvalid,
            self.current_span(),
        ))
    }

    /// Reject a literal followed by a same-line operand in the retired predicate form.
    ///
    /// The field-member and line guards keep adjacent declarations/statements from
    /// being mistaken for the old prefix syntax. This lookahead consumes nothing;
    /// its error carries a replacement expression rather than constructing one.
    pub(super) fn reject_retired_literal_prefix_predicate(&self) -> Result<(), ParseError> {
        let Some((predicate, replacement)) = self.literal_prefix_predicate_replacement() else {
            return Ok(());
        };
        if !self.peek_at_one_starts_prefix_operand()
            || self.looks_like_following_field_member()
            || !self.operand_starts_same_line()
        {
            return Ok(());
        }
        Err(self
            .expected_expression_error(DiagnosticId::RetiredPrefixPredicate)
            .with_arg("predicate", predicate)
            .with_arg("replacement", replacement))
    }

    /// Whether the token after the current one starts on the same source line.
    ///
    /// The retired prefix-predicate forms (`falsum <operand>`) are legacy
    /// single-line expressions. A literal at the end of a statement followed
    /// by the next statement's first token (`return false` then `j ← j + 1`)
    /// reads identically at the token level, so firing across a line break
    /// would reject valid statement sequences.
    pub(crate) fn operand_starts_same_line(&self) -> bool {
        let slot = self.non_trivia_indices.partition_point(|&i| i < self.pos);
        let Some(&this_idx) = self.non_trivia_indices.get(slot) else {
            return false;
        };
        let Some(&next_idx) = self.non_trivia_indices.get(slot + 1) else {
            return true;
        };
        !self.tokens[this_idx + 1..next_idx]
            .iter()
            .any(|token| token.kind == TokenKind::Newline)
    }

    /// Whether the token one ahead would start a value (prefix) operand.
    ///
    /// Non-identifier tokens use the static `can_start_prefix_operand`
    /// predicate. A tokenless keyword arrives as an `Ident`, so resolve its
    /// Latin identity against the keyword registry: only expression-primary
    /// claims (owners `Constructor`, `BuiltinCall`, `Literal`,
    /// `ExpressionIntroducer`) start value operands; statement, declaration,
    /// and type keywords are grammar structure, not operands. This prevents a
    /// value followed by a statement keyword from looking like a retired prefix
    /// predicate. The separate same-line guard also protects statement boundaries.
    pub(crate) fn peek_at_one_starts_prefix_operand(&self) -> bool {
        match self.peek_at(1).kind {
            TokenKind::Ident(sym) => self.ident_starts_prefix_operand(sym),
            ref kind => Self::can_start_prefix_operand(kind),
        }
    }

    /// Return the canonical diagnostic predicate and replacement, or `None` if unclaimed.
    ///
    /// The keyword claim is reader-aware; these static strings describe the
    /// migration rather than serve as replacement tokens inserted into the source.
    pub(super) fn literal_prefix_predicate_replacement(
        &self,
    ) -> Option<(&'static str, &'static str)> {
        // Boolean tests compare values with equality because `est` takes a
        // type. The null-value replacement instead names the null type
        // (`nihil`), so that diagnostic recommends a type test.
        if self.check_keyword_ident(TokenKind::Verum) {
            Some(("verum", "value ≡ verum"))
        } else if self.check_keyword_ident(TokenKind::Falsum) {
            Some(("falsum", "value ≡ falsum"))
        } else if self.check_keyword_ident(TokenKind::Nulla) {
            Some(("nulla", "value est nihil"))
        } else {
            None
        }
    }

    /// Recognize a following type/name pair to avoid a false prefix-predicate error.
    pub(super) fn looks_like_following_field_member(&self) -> bool {
        self.can_start_type_name(&self.peek_at(1).kind)
            && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
    }

    /// Recognize a primitive/width spelling or an initially uppercase nominal candidate.
    ///
    /// Reader type maps are applied before the built-in test. Capitalization is
    /// only a syntax heuristic; this does not query declarations or resolve a type.
    pub(super) fn can_start_type_name(&self, kind: &TokenKind) -> bool {
        match kind {
            TokenKind::Ident(sym) => {
                let name = self.interner.resolve(*sym);
                // Resolve a localized type spelling to its latin identity
                // before matching the conversion-type list (`string` →
                // `text` under the en pack), so the field-boundary guard
                // fires under every reader locale.
                let latin = self
                    .reader_type_latin_keys
                    .get(name)
                    .map_or(name, String::as_str);
                Self::is_conversion_type_keyword(latin) || Self::is_capitalized_type_name(name)
            }
            _ => false,
        }
    }
}
