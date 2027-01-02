use super::*;

impl Parser {
    /// Parse `reducta ex … fer init ut carry …` without lowering its carried state.
    pub(super) fn parse_carried_reduce_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        let LoopClauses {
            clauses,
            apud,
            de_mode,
        } = self.parse_loop_clauses(false)?;
        if self.is_keyword_key(radix_lexer::KeywordId::Pro) {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryGroupRefused));
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Filum) {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryLaneRefused));
        }
        if !self.is_keyword_key(radix_lexer::KeywordId::Fer) {
            return Err(self.reduce_operator_error(DiagnosticId::ReductionRequiresVia));
        }
        self.advance();
        let init = Box::new(self.parse_expression()?);
        self.expect_keyword_issue(TokenKind::Ut, DiagnosticId::ReductionCarryRequiresAs)?;
        if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryRequiresAs));
        }
        let carry = self.parse_ident()?;
        let LoopBinders {
            mutability,
            bindings,
            conversions,
        } = self.parse_loop_binders(&clauses, de_mode)?;
        // The binder tail is refused here, not dropped: the carried reduction
        // has no element-conversion lowering of its own.
        if let Some(tail) = conversions.iter().flatten().flatten().next() {
            return Err(self.reduce_named_error_at(
                DiagnosticId::ReductionCarryBinderConversionRefused,
                tail.span,
            ));
        }
        let mirrors_head = bindings.len() == clauses.len()
            && bindings
                .iter()
                .zip(&clauses)
                .all(|(bindings, clause)| bindings.len() == clause.sources.len());
        if !mirrors_head {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryBinderArity));
        }
        let filters = self.parse_loop_filters()?;
        let previous_depth = self.carried_body_depth;
        self.carried_body_depth = previous_depth.saturating_add(1);
        let body_result = self.parse_reduce_body();
        self.carried_body_depth = previous_depth;
        let body = body_result?;
        if self.is_keyword_key(radix_lexer::KeywordId::Vel) || self.check(&TokenKind::Coalesce) {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryCoalesceRefused));
        }
        let span = start.merge(self.previous_span());
        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::CarriedReduce(Box::new(CarriedReduceExpr {
                clauses,
                apud: apud
                    .into_iter()
                    .map(|group| group.into_iter().map(|item| item.binding).collect())
                    .collect(),
                init,
                carry,
                mutability,
                bindings,
                filters,
                body,
            })),
            span,
        })
    }

    /// Parse `reducta via Op ex source` and its remaining optional clauses.
    ///
    /// coordinate binders, group key, `thread` name, and binder/body are retained for
    /// semantic checking; this does not evaluate the reduction or validate source shape.
    /// A barred loop-source context must not consume the loop's binder as a body.
    /// Built-in operator words resolve to `ReductionOperator::Word`, unclaimed
    /// identifiers parse as `ReductionOperator::Param` for semantic policy-scope
    /// validation, and missing introducers, glyphs, or claimed non-operator
    /// keywords return named parse errors.
    pub(super) fn parse_reduce_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        if !self.eat_keyword_ident(TokenKind::Via) {
            return Err(self.reduce_operator_error(DiagnosticId::ReductionRequiresVia));
        }
        let op = match self.peek().kind {
            TokenKind::Ident(sym) => match self.keyword_claim_id(sym) {
                Some(radix_lexer::KeywordId::Summa) => ReductionOperator::Word(ReduceOp::Sum),
                Some(radix_lexer::KeywordId::Factum) => ReductionOperator::Word(ReduceOp::Product),
                Some(radix_lexer::KeywordId::Maxima) => ReductionOperator::Word(ReduceOp::Max),
                Some(radix_lexer::KeywordId::Minima) => ReductionOperator::Word(ReduceOp::Min),
                Some(radix_lexer::KeywordId::Argmaxima) => {
                    ReductionOperator::Word(ReduceOp::ArgMax)
                }
                Some(radix_lexer::KeywordId::Argminima) => {
                    ReductionOperator::Word(ReduceOp::ArgMin)
                }
                Some(radix_lexer::KeywordId::Omnia) => ReductionOperator::Word(ReduceOp::All),
                Some(radix_lexer::KeywordId::Quilibet) => ReductionOperator::Word(ReduceOp::Any),
                Some(radix_lexer::KeywordId::Numeratio) => ReductionOperator::Word(ReduceOp::Count),
                Some(radix_lexer::KeywordId::Prima) => ReductionOperator::Word(ReduceOp::First),
                None => ReductionOperator::Param(Ident {
                    name: sym,
                    span: self.current_span(),
                }),
                Some(_) => {
                    return Err(
                        self.reduce_operator_error(DiagnosticId::ParseReductionUnknownOperator)
                    );
                }
            },
            _ => {
                return Err(self.reduce_operator_error(DiagnosticId::ParseReductionUnknownOperator));
            }
        };
        self.advance();
        self.parse_reduce_after_op(start, op, false)
    }

    /// Parse the reduction clauses after the operator (`reducta via Op` or a
    /// glyph head `Σ` / `Π` / `∀` / `∃` / `⊓` / `⊔`).
    pub(super) fn parse_reduce_after_op(
        &mut self,
        start: Span,
        op: ReductionOperator,
        glyph: bool,
    ) -> Result<Expr, ParseError> {
        // Captured before the source parses (see `parse_sort_expr`): a loop
        // head's `fixum name {` binder is not this expression's body.
        let body_barred = self.sort_body_barred_at == Some(self.expression_contexts);
        // The source is tight (ruling 2026-11-16): one operand, a parenthesized expression, or
        // a written range with operand bounds. A following operator, including `vel`, applies to
        // the reduction's result, so `reducta via summa ex xs + 1` is `(… ex xs) + 1`.
        let source = self.parse_reduce_source(true)?;
        if !body_barred
            && self.check_keyword_ident(TokenKind::Et)
            && let Some(error) = self.retired_lockstep_and(0, true)
        {
            return Err(error);
        }
        // `cum` joins lockstep sources; the canonical old `et` spelling is
        // reported above as retired. A loop-head depth belongs to the enclosing
        // clause, which owns its own joins.
        let joins_allowed = !body_barred;
        let mut lockstep = Vec::new();
        if joins_allowed {
            while self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                let extra = self.parse_reduce_source(false)?;
                lockstep.push(extra);
                if self.check_keyword_ident(TokenKind::Et)
                    && let Some(error) = self.retired_lockstep_and(0, true)
                {
                    return Err(error);
                }
            }
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Fer) {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCarryViaExclusive));
        }
        // A comma clause (`, ex …`) belongs to a loop head, never a reduction head.
        if self.check(&TokenKind::Comma)
            && (matches!(
                self.keyword_ident_at(1),
                Some(TokenKind::Ex | TokenKind::Ante | TokenKind::Usque | TokenKind::Ab)
            ) || self.is_keyword_key_at(1, radix_lexer::KeywordId::Retro))
        {
            return Err(self.reduce_named_error(DiagnosticId::ReductionCommaClause));
        }
        let lockstep_active = !lockstep.is_empty();
        let apud = if self.eat_keyword_ident(TokenKind::Apud) {
            self.parse_labeled_coordinate_clause()?
        } else {
            Vec::new()
        };
        let group = if self.is_keyword_key(radix_lexer::KeywordId::Pro) {
            if lockstep_active {
                return Err(self.reduce_named_error(DiagnosticId::ReductionLockstepGroupRefused));
            }
            self.advance();
            let group = if self.check(&TokenKind::LBracket) {
                self.parse_primary()?
            } else {
                // GRAMMAR: group_key := unary. A trailing `vel` is not
                // part of the key: it coalesces the reduction's result.
                self.parse_unary_inner()?
            };
            Some(Box::new(group))
        } else {
            None
        };
        let thread = if self.is_keyword_key(radix_lexer::KeywordId::Filum) {
            self.advance();
            Some(self.parse_thread_lane_directive()?)
        } else {
            None
        };
        if !body_barred
            && self.binder_head_word_at(0)
            && let Some(error) = self.retired_lockstep_and(0, true)
        {
            return Err(error);
        }
        let has_body = !body_barred && self.inline_lockstep_body_head();
        if !body_barred
            && !has_body
            && self.binder_head_word_at(0)
            && let TokenKind::Ident(ty) = self.peek_at(1).kind
            && let TokenKind::Ident(binder) = self.peek_at(2).kind
            && matches!(
                self.peek_at(3).kind,
                TokenKind::LBrace | TokenKind::Therefore
            )
        {
            return Err(ParseError::from_id(
                DiagnosticId::ReductionBinderTypeBeforeName,
                ParseErrorKind::BlockAbsent,
                self.peek_at(2).span,
            )
            .with_arg("block", "{ ... }")
            .with_arg("ergo", self.keyword_surface(radix_lexer::KeywordId::Ergo))
            .with_arg("type", self.interner.resolve(ty).to_owned())
            .with_arg("binder", self.interner.resolve(binder).to_owned()));
        }
        let (
            mutability,
            binding,
            binding_pattern,
            lockstep_bindings,
            binding_conversion,
            lockstep_binding_conversions,
            filters,
            body,
        ) = if has_body {
            let mutability = self.parse_binder_mutability()?;
            if self.check(&TokenKind::LBracket) {
                let pattern = self.parse_binding_pattern()?;
                let filters = self.parse_loop_filters()?;
                let body = Some(self.parse_reduce_body()?);
                (
                    mutability,
                    None,
                    Some(pattern),
                    Vec::new(),
                    None,
                    Vec::new(),
                    filters,
                    body,
                )
            } else {
                let mut binders = Vec::new();
                let mut conversions = Vec::new();
                loop {
                    binders.push(self.parse_ident()?);
                    let conversion = if self.check(&TokenKind::Conversio) {
                        let arrow_span = self.current_span();
                        self.advance();
                        Some(self.with_block_brace_barred(|p| p.parse_conversion_tail(arrow_span))?)
                    } else {
                        None
                    };
                    conversions.push(conversion);
                    if !self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                        break;
                    }
                }
                let binding = Some(binders.remove(0));
                let binding_conversion = conversions.remove(0);
                let filters = self.parse_loop_filters()?;
                let body = Some(self.parse_reduce_body()?);
                (
                    mutability,
                    binding,
                    None,
                    binders,
                    binding_conversion,
                    conversions,
                    filters,
                    body,
                )
            }
        } else {
            if !body_barred
                && (self.is_keyword_key(radix_lexer::KeywordId::Donec)
                    || self.is_keyword_key(radix_lexer::KeywordId::Dum))
            {
                let diag = if self.is_keyword_key(radix_lexer::KeywordId::Dum) {
                    DiagnosticId::ReduceWhileRefused
                } else {
                    DiagnosticId::ReduceUntilRefused
                };
                let kw_span = self.current_span();
                self.advance();
                self.parse_expression()?;
                self.errors
                    .push(ParseError::from_id(diag, ParseErrorKind::Expected, kw_span));
            }
            (
                AstMutability::Immutable,
                None,
                None,
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                None,
            )
        };
        if lockstep_active && !has_body {
            return Err(
                self.reduce_named_error_at(DiagnosticId::ReductionLockstepRequiresBody, start)
            );
        }
        if has_body {
            let expected = 1 + lockstep.len();
            let actual = 1 + lockstep_bindings.len();
            if actual != expected {
                return Err(ParseError::from_id(
                    DiagnosticId::ReductionLockstepBinderArity,
                    ParseErrorKind::Expected,
                    self.current_span(),
                )
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()));
            }
        }
        // A following `vel` is the ordinary coalesce operator on the reduction's result,
        // parsed by the caller; the reduction owns no identity slot.
        let identity = None;
        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::Reduce(Box::new(ReduceExpr {
                glyph,
                op,
                source: Box::new(source),
                lockstep,
                apud,
                group,
                filum: thread,
                mutability,
                binding,
                binding_pattern,
                lockstep_bindings,
                binding_conversion,
                lockstep_binding_conversions,
                filters,
                body,
                identity,
            })),
            span: start.merge(self.previous_span()),
        })
    }

    /// Parse one map source at the equality tier under the nesting budget.
    ///
    /// A source such as `mapa ex …` re-enters [`Self::parse_map_expr`] through
    /// the primary atom without passing through the budgeted
    /// [`Self::parse_expression`] entry, so the source charges a grammar level
    /// here; a deep chain of map heads then fails closed instead of exhausting
    /// the stack. The enclosing block body keeps `{` reserved.
    pub(super) fn parse_map_source(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::ExpressionInvalid, start, |parser| {
            parser.with_block_brace_barred(Self::parse_equality)
        })
    }

    /// Parse the staged field map clauses in source order.
    pub(super) fn parse_map_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        self.expect_keyword_ident(TokenKind::Ex)?;
        // Unlike itera and reducta, map retains `et` as its lockstep separator.
        let mut sources = vec![self.parse_map_source()?];
        while self.eat_keyword_ident(TokenKind::Et) {
            sources.push(self.parse_map_source()?);
        }
        if self.check(&TokenKind::Comma) {
            return Err(self.map_comma_error());
        }
        let apud = if self.eat_keyword_ident(TokenKind::Apud) {
            Some(self.parse_labeled_coordinate_clause()?)
        } else {
            None
        };
        let mut bindings = Vec::new();
        if self.eat_keyword_ident(TokenKind::Sit) {
            bindings.push(self.parse_ident()?);
            while self.eat_keyword_ident(TokenKind::Et) {
                bindings.push(self.parse_ident()?);
            }
            if self.check(&TokenKind::Comma) {
                return Err(self.map_comma_error());
            }
        }
        let conversion = if self.eat(&TokenKind::Arrow) {
            Some(self.with_block_brace_barred(|p| p.parse_type())?)
        } else {
            None
        };
        // Parse contextual `stop` in the term so lowering can enforce its
        // control-flow boundary, even without an enclosing carried reduction.
        let previous_depth = self.carried_body_depth;
        self.carried_body_depth = previous_depth.saturating_add(1);
        let body_result = self.parse_block();
        self.carried_body_depth = previous_depth;
        let body = body_result?;
        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::Map(Box::new(MapExpr {
                sources,
                apud,
                binders: bindings,
                conversion,
                body,
            })),
            span: start.merge(self.previous_span()),
        })
    }

    pub(super) fn map_comma_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::MapHeadCommaRefused,
            ParseErrorKind::DeclarationInvalid,
            self.current_span(),
        )
    }

    /// Parse the ordered prefix scan, retaining a required `thread` binder/body.
    ///
    /// The cursor is on the claimed head. `via Op`, `ex source`, `apud`, and
    /// `thread NAME sit NAME block` are required in that order, with optional
    /// total, group, and order clauses in their fixed slots. Omitted total/order
    /// default to inclusive/ascending; an absent group is `None`. Unknown slot
    /// keywords return localized choice diagnostics. Unlike reduction, no
    /// identity clause attaches here: a following `vel` wraps the complete scan.
    pub(super) fn parse_scan_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        self.expect_keyword_ident(TokenKind::Via)?;
        let op = match self.peek().kind {
            TokenKind::Ident(sym) => match self.keyword_claim_id(sym) {
                Some(radix_lexer::KeywordId::Summa) => ReductionOperator::Word(ReduceOp::Sum),
                Some(radix_lexer::KeywordId::Factum) => ReductionOperator::Word(ReduceOp::Product),
                Some(radix_lexer::KeywordId::Maxima) => ReductionOperator::Word(ReduceOp::Max),
                Some(radix_lexer::KeywordId::Minima) => ReductionOperator::Word(ReduceOp::Min),
                Some(radix_lexer::KeywordId::Argmaxima) => {
                    ReductionOperator::Word(ReduceOp::ArgMax)
                }
                Some(radix_lexer::KeywordId::Argminima) => {
                    ReductionOperator::Word(ReduceOp::ArgMin)
                }
                Some(radix_lexer::KeywordId::Prima) => ReductionOperator::Word(ReduceOp::First),
                Some(radix_lexer::KeywordId::Omnia) => ReductionOperator::Word(ReduceOp::All),
                Some(radix_lexer::KeywordId::Quilibet) => ReductionOperator::Word(ReduceOp::Any),
                Some(radix_lexer::KeywordId::Numeratio) => ReductionOperator::Word(ReduceOp::Count),
                None => ReductionOperator::Param(Ident {
                    name: sym,
                    span: self.current_span(),
                }),
                Some(_) => return Err(self.scan_operator_error()),
            },
            _ => return Err(self.scan_operator_error()),
        };
        self.advance();

        let total = if self.is_keyword_key(radix_lexer::KeywordId::ScanTotal) {
            self.advance();
            let total = if self.current_is_scan_total(radix_lexer::KeywordId::ScanInclusive) {
                ScanTotal::Inclusive
            } else if self.current_is_scan_total(radix_lexer::KeywordId::ScanExclusive) {
                ScanTotal::Exclusive
            } else {
                return Err(self.scan_total_error());
            };
            self.advance();
            total
        } else {
            ScanTotal::Inclusive
        };

        self.expect_keyword_ident(TokenKind::Ex)?;
        let source = Box::new(self.parse_expression()?);
        if !self.eat_keyword_ident(TokenKind::Apud) {
            return Err(self.scan_expected_keyword_error(&[radix_lexer::KeywordId::Apud]));
        }
        let apud = self.parse_coordinate_clause()?;
        let group = if self.is_keyword_key(radix_lexer::KeywordId::Pro) {
            self.advance();
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        let order = if self.is_keyword_key(radix_lexer::KeywordId::ScanOrder) {
            self.advance();
            let order = match self.peek().kind {
                TokenKind::Ident(sym) => match self.keyword_claim_id(sym) {
                    Some(radix_lexer::KeywordId::Ascendens) => SortDirection::Ascending,
                    Some(radix_lexer::KeywordId::Descendens) => SortDirection::Descending,
                    _ => return Err(self.scan_order_error()),
                },
                _ => return Err(self.scan_order_error()),
            };
            self.advance();
            order
        } else {
            SortDirection::Ascending
        };

        if !self.is_keyword_key(radix_lexer::KeywordId::Filum) {
            return Err(self.scan_expected_keyword_error(&[radix_lexer::KeywordId::Filum]));
        }
        self.advance();
        let thread = self.parse_thread_lane_directive()?;
        self.expect_keyword_ident(TokenKind::Sit)?;
        let binding = self.parse_ident()?;
        let binding_conversion = if self.check_keyword(&TokenKind::Conversio) {
            let arrow = self.current_span();
            self.advance();
            Some(self.with_block_brace_barred(|p| p.parse_conversion_tail(arrow))?)
        } else {
            None
        };
        if let TokenKind::Ident(name) = self.peek().kind
            && !self.check(&TokenKind::LBrace)
        {
            return Err(ParseError::from_id(
                DiagnosticId::ScanBinderTypeBeforeName,
                ParseErrorKind::BlockAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }")
            .with_arg("ergo", self.keyword_surface(radix_lexer::KeywordId::Ergo))
            .with_arg("type", self.interner.resolve(binding.name).to_owned())
            .with_arg("binder", self.interner.resolve(name).to_owned()));
        }
        let body = self.parse_reduce_body()?;

        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::Scan(Box::new(ScanExpr {
                op,
                total,
                source,
                apud,
                group,
                order,
                filum: thread,
                binding,
                binding_conversion,
                body,
            })),
            span: start.merge(self.previous_span()),
        })
    }

    /// Report the reduction words recognized in the scan operator slot.
    pub(super) fn scan_operator_error(&self) -> ParseError {
        use radix_lexer::KeywordId;
        self.scan_expected_keyword_error(&[
            KeywordId::Summa,
            KeywordId::Factum,
            KeywordId::Maxima,
            KeywordId::Minima,
            KeywordId::Argmaxima,
            KeywordId::Argminima,
            KeywordId::Prima,
            KeywordId::Omnia,
            KeywordId::Quilibet,
            KeywordId::Numeratio,
        ])
    }

    /// Report the two reader spellings accepted after the scan-total introducer.
    pub(super) fn scan_total_error(&self) -> ParseError {
        self.scan_expected_keyword_error(&[
            radix_lexer::KeywordId::ScanInclusive,
            radix_lexer::KeywordId::ScanExclusive,
        ])
    }

    /// Whether the word at the cursor spells the given scan-total identity.
    ///
    /// The scan-total words may share their spelling with the range words
    /// (`inclusive` is both `usque` and `scan_inclusive`), and the reverse map
    /// gives that spelling to the range word. Accept the scan key's pack surface
    /// as well as its claim key so a shared spelling still fills this slot.
    pub(super) fn current_is_scan_total(&self, key: radix_lexer::KeywordId) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        self.keyword_claim_id(sym) == Some(key)
            || self.interner.resolve(sym) == self.keyword_surface(key).as_str()
    }

    /// Report the ascending/descending choices for an explicit scan-order clause.
    pub(super) fn scan_order_error(&self) -> ParseError {
        self.scan_expected_keyword_error(&[
            radix_lexer::KeywordId::Ascendens,
            radix_lexer::KeywordId::Descendens,
        ])
    }

    /// Build a current-span `Expected` error listing reader-specific keyword choices.
    ///
    /// `keys` contains typed canonical keyword identities, not authored spellings. Alternatives
    /// are joined with the reader's logical-OR word for the shared diagnostic row.
    pub(super) fn scan_expected_keyword_error(
        &self,
        keys: &[radix_lexer::KeywordId],
    ) -> ParseError {
        let keyword = keys
            .iter()
            .map(|&key| self.keyword_surface(key))
            .collect::<Vec<_>>()
            .join(&format!(
                " {} ",
                self.keyword_surface(radix_lexer::KeywordId::Aut)
            ));
        ParseError::from_id(
            DiagnosticId::ExpectedKeyword,
            ParseErrorKind::Expected,
            self.current_span(),
        )
        .with_arg("keyword", keyword)
    }

    /// Parse the `ordinata via Direction (ex | de) source [body]` expression.
    ///
    /// The caller has claimed the head but not consumed it. Direction is claimed
    /// by canonical keyword key after `via`; the source mode is `ex` (values)
    /// or `de` (keys). An optional binder/block is retained as the sort-key body
    /// unless the enclosing loop bars it at this expression depth. Without a
    /// body, `binding` and `body` are `None` and mutability is the immutable
    /// placeholder. Missing/unknown introducers return named errors listing the
    /// reader's choices; source suitability and key typing are checked later.
    pub(super) fn parse_sort_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        if self.is_keyword_key(radix_lexer::KeywordId::Ab)
            || self.is_keyword_key(radix_lexer::KeywordId::Ante)
            || self.is_keyword_key(radix_lexer::KeywordId::Usque)
        {
            return Err(ParseError::from_id(
                DiagnosticId::SortRangeBeforeSource,
                ParseErrorKind::Unexpected,
                self.current_span(),
            ));
        }
        if !self.eat_keyword_ident(TokenKind::Via) {
            let source_span = self.current_span();
            let source_mode = if self.eat_keyword_ident(TokenKind::Ex) {
                Some(SortSourceMode::Values)
            } else if self.eat_keyword_ident(TokenKind::De) {
                Some(SortSourceMode::Keys)
            } else {
                None
            };
            if let Some(source_mode) = source_mode {
                let source = self.parse_expression()?;
                if self.is_keyword_key(radix_lexer::KeywordId::Secundum) {
                    return self.parse_sort_keys_after_by(start, source_mode, source);
                }
                let mut err = self.sort_error(DiagnosticId::SortRequiresVia, "directions");
                err.span = source_span;
                return Err(err);
            }
            return Err(self.sort_error(DiagnosticId::SortRequiresVia, "directions"));
        }
        let direction = match self.peek().kind {
            TokenKind::Ident(sym) => match self.keyword_claim_id(sym) {
                Some(radix_lexer::KeywordId::Ascendens) => {
                    SortOrder::Word(SortDirection::Ascending)
                }
                Some(radix_lexer::KeywordId::Descendens) => {
                    SortOrder::Word(SortDirection::Descending)
                }
                None => SortOrder::Param(Ident {
                    name: sym,
                    span: self.current_span(),
                }),
                Some(_) => {
                    return Err(
                        self.sort_error(DiagnosticId::ParseSortUnknownDirection, "directions")
                    );
                }
            },
            _ => return Err(self.sort_error(DiagnosticId::ParseSortUnknownDirection, "directions")),
        };
        self.advance();
        let source_mode = if self.eat_keyword_ident(TokenKind::Ex) {
            SortSourceMode::Values
        } else if self.eat_keyword_ident(TokenKind::De) {
            SortSourceMode::Keys
        } else {
            return Err(self.sort_error(DiagnosticId::SortRequiresSource, "sources"));
        };
        // Captured before the source parses: a nested expression context
        // moves the counter, and the bar applies to this expression's depth.
        let body_barred = self.sort_body_barred_at == Some(self.expression_contexts);
        let source = self.parse_expression()?;
        let has_body = !body_barred
            && (self.inline_body_head()
                || (self.binder_head_word_at(0)
                    && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
                    && self.peek_at(2).kind == TokenKind::Therefore));
        let (mutability, binding, body) = if has_body {
            (
                self.parse_binder_mutability()?,
                Some(self.parse_ident()?),
                Some(self.parse_reduce_body()?),
            )
        } else {
            (AstMutability::Immutable, None, None)
        };
        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::Sort(Box::new(SortExpr {
                direction,
                source_mode,
                source: Box::new(source),
                mutability,
                binding,
                body,
            })),
            span: start.merge(self.previous_span()),
        })
    }

    /// Parse `secundum [<key> <triangle>, ...] [ab|ante|usque <expr>]` after `ordinata ex|de <source>`.
    fn parse_sort_keys_after_by(
        &mut self,
        start: Span,
        source_mode: SortSourceMode,
        source: Expr,
    ) -> Result<Expr, ParseError> {
        self.advance(); // consume `secundum` / `by`
        if !self.eat(&TokenKind::LBracket) {
            return Err(ParseError::from_id(
                DiagnosticId::SortKeysEmpty,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        if self.check(&TokenKind::RBracket) {
            return Err(ParseError::from_id(
                DiagnosticId::SortKeysEmpty,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        let mut keys = Vec::new();
        loop {
            let key = self.parse_ident()?;
            let key_name = self.interner.resolve(key.name).to_owned();
            let Some(direction) = Self::sort_triangle_direction(&self.peek().kind) else {
                return Err(ParseError::from_id(
                    DiagnosticId::SortKeyMissingDirection,
                    ParseErrorKind::Expected,
                    self.current_span(),
                )
                .with_arg("key", key_name));
            };
            let dir_span = self.current_span();
            self.advance();
            if Self::sort_triangle_direction(&self.peek().kind).is_some() {
                return Err(ParseError::from_id(
                    DiagnosticId::SortKeyDuplicateDirection,
                    ParseErrorKind::Unexpected,
                    self.current_span(),
                )
                .with_arg("key", key_name));
            }
            keys.push(SortKeySpec {
                span: key.span.merge(dir_span),
                key,
                direction,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ArrayLiteralEnd)?;
        let range_mode = if self.is_keyword_key(radix_lexer::KeywordId::Ab) {
            Some(SortRangeMode::Range)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Ante) {
            Some(SortRangeMode::Exclusive)
        } else if self.is_keyword_key(radix_lexer::KeywordId::Usque) {
            Some(SortRangeMode::Inclusive)
        } else {
            None
        };
        let range = if let Some(mode) = range_mode {
            let range_start = self.current_span();
            self.advance();
            let expr = Box::new(self.parse_expression()?);
            let span = range_start.merge(self.previous_span());
            Some(SortRangeClause { mode, expr, span })
        } else {
            None
        };
        Ok(Expr {
            id: self.next_id(),
            kind: ExprKind::SortKeys(Box::new(SortKeysExpr {
                source_mode,
                source: Box::new(source),
                keys,
                range,
            })),
            span: start.merge(self.previous_span()),
        })
    }

    const fn sort_triangle_direction(kind: &TokenKind) -> Option<SortKeyDirection> {
        match kind {
            TokenKind::TriangleUpFilled => Some(SortKeyDirection::AscNullsLast),
            TokenKind::TriangleDownFilled => Some(SortKeyDirection::DescNullsLast),
            TokenKind::TriangleUpHollow => Some(SortKeyDirection::AscNullsFirst),
            TokenKind::TriangleDownHollow => Some(SortKeyDirection::DescNullsFirst),
            _ => None,
        }
    }

    /// Malformed sort expression: a named `PARSE001` issue listing the words
    /// the active locale pack accepts in the failing slot.
    pub(super) fn sort_error(&self, id: DiagnosticId, list: &'static str) -> ParseError {
        use radix_lexer::KeywordId;
        let keys: &[KeywordId] = if list == "directions" {
            &[KeywordId::Ascendens, KeywordId::Descendens]
        } else {
            &[KeywordId::Ex, KeywordId::De]
        };
        let words = keys
            .iter()
            .map(|&key| self.keyword_surface(key))
            .collect::<Vec<_>>()
            .join(", ");
        ParseError::from_id(id, ParseErrorKind::Expected, self.current_span()).with_arg(list, words)
    }

    /// Build a named reduction error with the reader's admitted operator spellings.
    pub(super) fn reduce_operator_error(&self, id: DiagnosticId) -> ParseError {
        use radix_lexer::KeywordId;
        let operators = [
            KeywordId::Summa,
            KeywordId::Factum,
            KeywordId::Maxima,
            KeywordId::Minima,
            KeywordId::Argmaxima,
            KeywordId::Argminima,
            KeywordId::Omnia,
            KeywordId::Quilibet,
            KeywordId::Numeratio,
            KeywordId::Prima,
        ]
        .iter()
        .map(|&key| self.keyword_surface(key))
        .collect::<Vec<_>>()
        .join(", ");
        ParseError::from_id(id, ParseErrorKind::Expected, self.current_span())
            .with_arg("operators", operators)
    }

    /// Whether a binder-mutability word, identifier, and `{` start at the cursor.
    ///
    /// Reduce and sort expressions attach such a head only outside a barred
    /// loop body; that guard stays with the caller.
    pub(super) fn inline_body_head(&self) -> bool {
        self.binder_head_word_at(0)
            && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && self.peek_at(2).kind == TokenKind::LBrace
    }

    /// Parse a reduction body: either a braced block or compact `∴ expr` (`{ return expr }`).
    pub(crate) fn parse_reduce_body(&mut self) -> Result<BlockStmt, ParseError> {
        if self.eat(&TokenKind::Therefore) {
            let start = self.previous_span();
            // A branch tail with its own body marker belongs to the enclosing
            // branch, not to the required expression following this joint.
            if self.check_keyword_ident(TokenKind::Secus)
                && (self.peek_at(1).kind == TokenKind::Therefore
                    || self.keyword_ident_at(1) == Some(TokenKind::Ergo))
            {
                return Err(self.invalid_expression_error(DiagnosticId::ExpectedExpression));
            }
            let expr = self.parse_expression()?;
            // An adjacent atom is not part of an expression. Do not silently
            // turn a statement payload such as `∴ print x` into two statements.
            // Clause words belong to the enclosing construct, in its reader locale.
            if !self.raw_newline_before_next_word()
                && matches!(
                    self.peek().kind,
                    TokenKind::Ident(_)
                        | TokenKind::String(_)
                        | TokenKind::AsciiString(_)
                        | TokenKind::Integer(_)
                        | TokenKind::BigInteger(_)
                        | TokenKind::FloatText { .. }
                )
                && !self.inline_lockstep_body_head()
                && !(self.binder_head_word_at(0)
                    && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
                    && self.keyword_ident_at(2) == Some(TokenKind::Ergo))
                && ![
                    radix_lexer::KeywordId::Pro,
                    radix_lexer::KeywordId::Filum,
                    radix_lexer::KeywordId::Fer,
                    radix_lexer::KeywordId::Ut,
                    radix_lexer::KeywordId::Cum,
                    radix_lexer::KeywordId::ScanOrder,
                ]
                .iter()
                .any(|&key| self.is_keyword_key(key))
                && ![
                    TokenKind::Apud,
                    TokenKind::Secus,
                    TokenKind::Sin,
                    TokenKind::Cape,
                    TokenKind::Casu,
                    TokenKind::Ceterum,
                ]
                .iter()
                .any(|kind| self.check_keyword_ident(kind.clone()))
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ExpectedExpression,
                    ParseErrorKind::ExpressionInvalid,
                    self.current_span(),
                ));
            }
            let span = start.merge(expr.span);
            let return_stmt = Stmt {
                id: self.next_id(),
                kind: StmtKind::Return(ReturnStmt {
                    value: Some(Box::new(expr)),
                }),
                span,
                annotations: Vec::new(),
                leading_trivia: Vec::new(),
                trailing_comment: None,
            };
            Ok(BlockStmt {
                statements: vec![return_stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span,
            })
        } else {
            self.parse_block()
        }
    }

    /// Whether a binder-mutability word, one or more `IDENTIFIER` binders joined
    /// by `cum`,
    /// and `{` or `∴` start at the cursor.
    ///
    /// A lockstep reduction body binds one name per source; the caller keeps
    /// the loop-body bar and checks the binder/source arity by name.
    pub(super) fn inline_lockstep_body_head(&self) -> bool {
        if self.binder_head_word_at(0) && self.peek_at(1).kind == TokenKind::LBracket {
            let mut offset = 1;
            let mut depth = 0usize;
            loop {
                match self.peek_at(offset).kind {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => {
                        depth -= 1;
                        if depth == 0 {
                            offset += 1;
                            break;
                        }
                    }
                    TokenKind::Eof => return false,
                    _ => {}
                }
                offset += 1;
            }
            return matches!(
                self.peek_at(offset).kind,
                TokenKind::LBrace | TokenKind::Therefore
            ) || self.keyword_ident_at(offset) == Some(TokenKind::Si)
                || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Donec)
                || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Dum);
        }
        if !self.binder_head_word_at(0) || !matches!(self.peek_at(1).kind, TokenKind::Ident(_)) {
            return false;
        }
        let mut offset = 2;
        loop {
            if matches!(
                self.peek_at(offset).kind,
                TokenKind::LBrace | TokenKind::Therefore
            ) || self.keyword_ident_at(offset) == Some(TokenKind::Si)
                || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Donec)
                || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Dum)
            {
                return true;
            }
            if self.peek_at(offset).kind == TokenKind::Conversio {
                offset += 1;
                let (mut parens, mut brackets, mut braces, mut angles) =
                    (0usize, 0usize, 0usize, 0usize);
                loop {
                    let kind = self.peek_at(offset).kind.clone();
                    if parens == 0 && brackets == 0 && braces == 0 && angles == 0 {
                        if matches!(kind, TokenKind::LBrace | TokenKind::Therefore)
                            || self.keyword_ident_at(offset) == Some(TokenKind::Si)
                            || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Donec)
                            || self.is_keyword_key_at(offset, radix_lexer::KeywordId::Dum)
                        {
                            return true;
                        }
                        if self.is_keyword_key_at(offset, radix_lexer::KeywordId::Cum)
                            && matches!(self.peek_at(offset + 1).kind, TokenKind::Ident(_))
                        {
                            offset += 2;
                            break;
                        }
                    }
                    match kind {
                        TokenKind::LParen => parens += 1,
                        TokenKind::RParen => parens = parens.saturating_sub(1),
                        TokenKind::LBracket => brackets += 1,
                        TokenKind::RBracket => brackets = brackets.saturating_sub(1),
                        TokenKind::LBrace => braces += 1,
                        TokenKind::RBrace => braces = braces.saturating_sub(1),
                        // Parenthesized and bracketed expressions can contain ASCII
                        // comparisons; only track type angles at the outer level.
                        TokenKind::LtAscii if parens == 0 && brackets == 0 && braces == 0 => {
                            angles += 1;
                        }
                        TokenKind::GtAscii if parens == 0 && brackets == 0 && braces == 0 => {
                            angles = angles.saturating_sub(1);
                        }
                        _ => {}
                    }
                    if kind == TokenKind::Eof {
                        return false;
                    }
                    offset += 1;
                }
                continue;
            }
            if !self.is_keyword_key_at(offset, radix_lexer::KeywordId::Cum)
                || !matches!(self.peek_at(offset + 1).kind, TokenKind::Ident(_))
            {
                return false;
            }
            offset += 2;
        }
    }

    /// Parse one tight reduction source.
    ///
    /// The first source is introduced by `ex`, or is an implied range word; a
    /// joined source is a bare operand or an implied range. A written range on
    /// either side of a join is refused by the caller.
    pub(super) fn parse_reduce_source(&mut self, requires_ex: bool) -> Result<Expr, ParseError> {
        if self.check_keyword_ident(TokenKind::Ante) || self.check_keyword_ident(TokenKind::Usque) {
            self.parse_implied_range(true)
        } else if self.starts_reverse_range() {
            self.parse_reverse_range(true)
        } else {
            if requires_ex {
                self.expect_keyword_issue(TokenKind::Ex, DiagnosticId::ReductionSource)?;
            }
            self.parse_or_rhs()
        }
    }

    /// Build a named `PARSE001` reduction refusal at the current token.
    pub(super) fn reduce_named_error(&self, id: DiagnosticId) -> ParseError {
        self.reduce_named_error_at(id, self.current_span())
    }

    /// Build a named `PARSE001` reduction refusal at a caller-selected span.
    pub(super) fn reduce_named_error_at(&self, id: DiagnosticId, span: Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, span)
    }

    /// Return the head word when a former reduction occurs in its old expression shape.
    ///
    /// The words remain ordinary identifiers everywhere else. Only the old
    /// head-plus-source-keyword pair is claimed, so the diagnostic can point
    /// directly to the migration site without reserving the operator word.
    pub(super) fn retired_reduction_expr_head(&self) -> Option<Symbol> {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return None;
        };
        (matches!(
            self.keyword_claim_id(sym),
            Some(
                radix_lexer::KeywordId::Summa
                    | radix_lexer::KeywordId::Maxima
                    | radix_lexer::KeywordId::Minima
            )
        ) && self.keyword_ident_at(1) == Some(TokenKind::Ex))
        .then_some(sym)
    }

    /// Consume a former reduction expression and report its named migration issue.
    pub(super) fn parse_retired_reduction_expr(&mut self, sym: Symbol) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let head = self.interner.resolve(sym).to_owned();
        self.advance();
        self.expect_keyword_issue(TokenKind::Ex, DiagnosticId::ReductionSource)?;
        let _source = self.parse_expression()?;
        if self.eat_keyword_ident(TokenKind::Apud) {
            self.parse_coordinate_clause()?;
        }
        if self.is_keyword_key(radix_lexer::KeywordId::Filum) {
            self.advance();
            self.parse_ident()?;
        }
        let has_term_body = self.inline_body_head();
        if has_term_body {
            self.parse_binder_mutability()?;
            self.parse_ident()?;
            self.parse_block()?;
        } else if self.eat_keyword_ident(TokenKind::Vel) {
            self.parse_expression()?;
        }
        Err(ParseError::from_id(
            DiagnosticId::ReductionLegacyHead,
            ParseErrorKind::DeclarationInvalid,
            start,
        )
        .with_arg("head", head))
    }
}
