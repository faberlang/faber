//! Executable statement parsing over the shared lexer token stream.
//!
//! Owns branches, loops, value and pattern dispatch, transfers, error handling, output,
//! entry blocks, and extraction. `decl.rs` owns statement dispatch, declaration grammar,
//! braced-block recovery, and the outer `Stmt` ID, span, annotations, and leading trivia.
//! `expr.rs`, `pattern.rs`, and `types.rs` own the embedded subgrammars. Successful results
//! here are untyped `radix_syntax` nodes, not checked control flow or executable actions.
//!
//! Statement parsers enter at the introducer and consume through their own body or payload;
//! shared tail helpers document when the introducer has already been consumed. Tokens must
//! come from the enclosing parser's EOF-terminated stream and interner. Constructed symbols,
//! parse-local node IDs, and source byte spans belong to that parse. Optional clauses use
//! `None` for authored absence; empty vectors mean no entries, except lists that explicitly
//! require a first element. Branch-link trivia stays with its `sin` or `secus` clause.
//!
//! A returned `ParseError` does not rewind the cursor: the program or block loop
//! accumulates it and synchronizes. Some migration checks instead append to
//! `Parser::errors` and return recovered syntax, so `Ok` does not prove a clean parse.
//! Shared expression/block nesting guards also apply, but not every local recursive helper
//! charges a level. Effects are limited to parser state, interning, allocation, and diagnostic
//! collection; parsing output or throw statements does not perform I/O or execute them.
//!
//! `radix-semantic` collects, resolves, and lowers this syntax to HIR, then checks types and
//! control-flow laws such as valid transfer contexts, coverage, ownership, and entry legality.
//! Those facts are deliberately not inferred from the syntax nodes built here.

use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Span, TokenKind};
#[allow(clippy::wildcard_imports)]
use radix_syntax::*;

/// Exact old allocator-scope introducer, retained only for a targeted migration error.
///
/// It is not a current keyword: only the old `cura STRING` statement shape is claimed.
pub(super) const RETIRED_CURA: &str = "cura";
/// Exact old allocator-requirement modifier, retained only for a migration diagnostic.
///
/// The function declaration parser recognizes its old post-parameter shape.
pub(super) const RETIRED_CURATA: &str = "curata";

/// The parsed head of an `itera` loop or carried `reducta`: its source
/// clauses, the binder groups shaped from the optional coordinate clause,
/// and whether the head was written in `de` (ownership) mode.
pub(super) struct LoopClauses {
    /// The loop's comma-separated source clauses; each carries its mode and
    /// its `et`/`and`-joined sources.
    pub(super) clauses: Vec<ForClause>,
    /// One coordinate-binding group per clause, reshaped from the optional `apud`
    /// coordinate clause.
    pub(super) apud: Vec<Vec<CoordinateBinding>>,
    /// Whether the head was written in `de` (ownership) mode.
    pub(super) de_mode: bool,
}

/// The binder series parsed from an `itera` or carried-`reducta` head.
pub(super) struct LoopBinders {
    /// Authored reassignment policy for the introduced bindings.
    pub(super) mutability: AstMutability,
    /// One binder group per clause, paired with the clause's sources.
    pub(super) bindings: Vec<Vec<BindingPattern>>,
    /// Per-binder conversion tails, same shape as `bindings`; `Some` only
    /// after a [`BindingPattern::Ident`] binder that wrote a `↦` tail.
    pub(super) conversions: Vec<Vec<Option<ConversionTail>>>,
}

/// Accumulates the independent parts of a fac header.
struct FacModifiers {
    runtime: DoModifier,
    discipline: DoDiscipline,
}

impl Default for FacModifiers {
    fn default() -> Self {
        Self {
            runtime: DoModifier::None,
            discipline: DoDiscipline::default(),
        }
    }
}

impl FacModifiers {
    /// Returns false for a repeated discipline or a second runtime word.
    fn add(&mut self, word: TokenKind) -> bool {
        let runtime = match word {
            TokenKind::Omnia => Some(DoModifier::All),
            TokenKind::Gregatim => Some(DoModifier::Batch),
            TokenKind::Machina => Some(DoModifier::Device),
            TokenKind::Idonea => Some(DoModifier::Eligible),
            _ => None,
        };
        if let Some(runtime) = runtime {
            if self.runtime != DoModifier::None {
                return false;
            }
            self.runtime = runtime;
            return true;
        }
        let flag = match word {
            TokenKind::Purus => &mut self.discipline.pure,
            TokenKind::Immutata => &mut self.discipline.readonly,
            TokenKind::Generis => &mut self.discipline.r#static,
            _ => return false,
        };
        if *flag {
            return false;
        }
        *flag = true;
        true
    }
}

// CONDITIONAL STATEMENTS

impl Parser {
    /// Parse `si` / `sin` / `secus` branching.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// si-stmt := `si` branch-tail
    /// branch-tail := expr if-body [cape-clause] [else-tail]
    /// else-tail := `secus` secus-clause | `sin` branch-tail
    /// secus-clause := if-body [cape-clause]
    /// if-body := block | `ergo` stmt | `∴` expr
    /// ```
    ///
    /// Branch bodies accept a block, `ergo` statement, or `∴` expression. `cape`
    /// attaches to the branch body being parsed, which preserves error-handling
    /// scope for nested `sin` chains. An absent `secus` or `sin` leaves `else_` as `None`.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing condition/body, invalid tail, or malformed catch.
    pub(super) fn parse_if_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Si)?;
        Ok(StmtKind::If(self.parse_if_tail()?))
    }

    /// Parse the shared condition/body/catch/tail after `si` or `sin` has been consumed.
    ///
    /// Each catch belongs to the immediately preceding branch, not the whole chain.
    ///
    /// A head that starts with the contextual `ubi` is ambiguous: `si ubi(c) ergo <stmt>`
    /// calls a binding named `ubi`, while `si ubi c ergo a secus b { … }` is a value
    /// conditional. The call-shaped reading is tried first at that expression depth
    /// (arguments can still contain prefix conditionals), and wins only when the whole
    /// statement, body and tail included, parses. Otherwise the speculative state,
    /// fold charges included, is discarded and the head is parsed normally.
    fn parse_if_tail(&mut self) -> Result<IfStmt, ParseError> {
        if self.conditional_start_is_call_shaped()
            && let Some(statement) = self.try_if_call_head()
        {
            return Ok(statement);
        }

        let saved = self.speculation_mark();
        match self.parse_expression_before_block() {
            Ok(cond) => self.parse_if_tail_after_head(Box::new(cond)),
            Err(error) if error.diagnostic_id == Some(DiagnosticId::ConditionalUngrouped) => {
                // `si ready et ubi(x) ergo ...`: the separator may belong to
                // the statement, not to the call inside the tighter operand.
                self.discard(saved);
                self.try_if_call_head().ok_or(error)
            }
            Err(error) => Err(error),
        }
    }

    fn try_if_call_head(&mut self) -> Option<IfStmt> {
        self.speculate(|parser| {
            let diagnostics = parser.errors.len();
            let depth = parser.expression_contexts.saturating_add(1);
            let cond = parser
                .with_conditional_calls_preferred(depth, Self::parse_expression_before_block)?;
            let statement = parser.parse_if_tail_after_head(Box::new(cond))?;
            // A recovered block is not a complete valid alternative.
            Ok((parser.errors.len() == diagnostics).then_some(statement))
        })
    }

    /// Parse the body, catch, and optional `secus`/`sin` tail after the head condition.
    fn parse_if_tail_after_head(&mut self, cond: Box<Expr>) -> Result<IfStmt, ParseError> {
        let then = self.parse_then_body()?;
        let catch = self.try_parse_catch_stmt()?;

        // Comments and blank lines between branches of one chain sit at the
        // ordinary statement-level divider position. Capture them as
        // branch-link leading trivia so they are preserved and claimed
        // instead of skipped as anonymous trivia.
        let else_ = if self.check_keyword_ident(TokenKind::Secus)
            || self.check_keyword_ident(TokenKind::Sin)
        {
            let leading_trivia = self.parse_leading_trivia();
            if self.eat_keyword_ident(TokenKind::Secus) {
                Some(self.parse_else_stmt(leading_trivia)?)
            } else {
                self.expect_keyword_ident(TokenKind::Sin)?;
                Some(ElseClause::ElseIf {
                    stmt: Box::new(self.parse_if_tail()?),
                    leading_trivia,
                })
            }
        } else {
            None
        };

        Ok(IfStmt {
            cond,
            then,
            catch,
            else_,
        })
    }

    /// Parse a braced, `ergo` statement, or `∴` expression body.
    ///
    /// `∴` produces the same valued-return statement as `ergo redde`.
    /// An `ergo` body is one full `Stmt`, including that statement's own optional clauses;
    /// this makes a catch on a nested statement bind before a catch on the outer branch.
    fn parse_then_body(&mut self) -> Result<IfBody, ParseError> {
        if self.check(&TokenKind::LBrace) {
            Ok(IfBody::Block(self.parse_block()?))
        } else if self.check(&TokenKind::Therefore) {
            let mut body = self.parse_reduce_body()?;
            let mut stmt = body.statements.remove(0);
            // Retain an inline arm comment as trivia on the synthetic return.
            if let Some(comment) = self.parse_inline_comment() {
                stmt.leading_trivia.push(Trivia::CommentLine(comment));
            }
            Ok(IfBody::Then(Box::new(stmt)))
        } else if self.eat_keyword_ident(TokenKind::Ergo) {
            Ok(IfBody::Then(Box::new(self.parse_stmt()?)))
        } else {
            Err(self.missing_block_error())
        }
    }

    /// Parse an already-consumed `secus` with the trivia captured at its branch link.
    ///
    /// Reject `secus si` rather than silently treating two statements as a `sin` alias.
    /// The result retains `leading_trivia` for either the braced or single-statement shape.
    fn parse_else_stmt(&mut self, leading_trivia: Vec<Trivia>) -> Result<ElseClause, ParseError> {
        if self.check_keyword_ident(TokenKind::Si) {
            return Err(self.expected_statement_error(DiagnosticId::ElseIfElseIf));
        }

        if self.check(&TokenKind::LBrace) {
            let body = self.parse_block()?;
            let catch = self.try_parse_catch_stmt()?;
            Ok(ElseClause::Block {
                body,
                catch,
                leading_trivia,
            })
        } else if self.check(&TokenKind::Therefore) {
            let mut body = self.parse_reduce_body()?;
            let mut stmt = body.statements.remove(0);
            if let Some(comment) = self.parse_inline_comment() {
                stmt.leading_trivia.push(Trivia::CommentLine(comment));
            }
            let stmt = Box::new(stmt);
            let catch = self.try_parse_catch_stmt()?;
            Ok(ElseClause::Stmt {
                stmt,
                catch,
                leading_trivia,
            })
        } else if self.eat_keyword_ident(TokenKind::Ergo) {
            let stmt = Box::new(self.parse_stmt()?);
            let catch = self.try_parse_catch_stmt()?;
            Ok(ElseClause::Stmt {
                stmt,
                catch,
                leading_trivia,
            })
        } else {
            Err(self.missing_block_error())
        }
    }

    /// Report a missing body without consuming the unexpected token.
    /// `ergo` is carried as the active reader-pack spelling for localized rendering.
    fn missing_block_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::BlockAbsent,
            ParseErrorKind::BlockAbsent,
            self.current_span(),
        )
        .with_arg("block", "{ ... }")
        .with_arg("ergo", self.keyword_surface(radix_lexer::KeywordId::Ergo))
    }

    /// Report `∴` in an illegal slot, rather than an invalid payload in a legal body.
    pub(super) fn therefore_wrong_context_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::ThereforeWrongContext,
            ParseErrorKind::ThereforeWrongContext,
            self.current_span(),
        )
    }

    // LOOP STATEMENTS

    /// Parse an `itera` loop and its ownership mode.
    ///
    /// A head is a comma-separated sequence of clauses. Each clause has one
    /// mode and one or more sources joined by `et`/`and`; binders mirror that
    /// grouping. The whole binder series is optional. Parenthesized `and`
    /// remains a boolean operator in a source.
    pub(super) fn parse_for_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Itera)?;

        let LoopClauses {
            clauses,
            apud,
            de_mode,
        } = self.parse_loop_clauses(true)?;
        // Lane identity remains locale-aware; semantic lowering owns its meaning.
        let thread = if matches!(
            self.peek().kind,
            TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Filum)
        ) {
            self.advance();
            let directive = self.parse_thread_lane_directive()?;
            if self.interner.resolve(directive.name) == "ordered" {
                return Err(ParseError::from_id(
                    DiagnosticId::ThreadOrderedLoopNoCombine,
                    ParseErrorKind::Expected,
                    directive.span,
                ));
            }
            Some(directive)
        } else {
            None
        };

        let LoopBinders {
            mutability,
            bindings,
            conversions,
        } = self.parse_loop_binders(&clauses, de_mode)?;
        let (guard, filter) = self.parse_for_guards()?;

        for clause in &clauses {
            for source in &clause.sources {
                if matches!(
                    source.kind,
                    ExprKind::Sort(_)
                        | ExprKind::SortKeys(_)
                        | ExprKind::Reduce(_)
                        | ExprKind::CarriedReduce(_)
                ) {
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::ForLoopSourceSortReduceUnbound,
                        ParseErrorKind::ExpressionInvalid,
                        source.span,
                    ));
                }
            }
        }
        // A written type followed by another name (`let f32 j`) parses the type
        // as the binder and leaves the name where a body must start. Report the
        // conversion form rather than the generic missing-block diagnostic.
        if guard.is_none()
            && filter.is_none()
            && let Some(BindingPattern::Ident(type_ident)) =
                bindings.last().and_then(|group| group.last())
            && let TokenKind::Ident(name_sym) = self.peek().kind
            && !self.check_keyword_ident(TokenKind::Ergo)
        {
            return Err(ParseError::from_id(
                DiagnosticId::ForLoopBinderTypeBeforeName,
                ParseErrorKind::BlockAbsent,
                self.current_span(),
            )
            .with_arg("block", "{ ... }")
            .with_arg("ergo", self.keyword_surface(radix_lexer::KeywordId::Ergo))
            .with_arg("type", self.interner.resolve(type_ident.name).to_owned())
            .with_arg("binder", self.interner.resolve(name_sym).to_owned()));
        }

        let body = self.parse_then_body()?;
        let catch = self.try_parse_catch_stmt()?;
        Ok(StmtKind::For(ForStmt {
            clauses,
            bindings,
            conversions,
            apud,
            filum: thread,
            mutability,
            guard,
            filter,
            body,
            catch,
        }))
    }

    /// Parse at most one `dum <cond>` (`while <cond>`) or `donec <cond>` (`until <cond>`)
    /// termination guard followed by at most one `si <cond>` (`if <cond>`) filter guard
    /// on a `for` (`itera`) loop head.
    pub(super) fn parse_for_guards(
        &mut self,
    ) -> Result<(Option<ForGuard>, Option<Expr>), ParseError> {
        let mut guard: Option<ForGuard> = None;
        let mut filter: Option<Expr> = None;
        loop {
            let polarity = if self.is_keyword_key(radix_lexer::KeywordId::Dum) {
                Some(ForGuardPolarity::While)
            } else if self.is_keyword_key(radix_lexer::KeywordId::Donec) {
                Some(ForGuardPolarity::Until)
            } else {
                None
            };
            if let Some(polarity) = polarity {
                let kw_span = self.current_span();
                self.advance();
                let cond = self.parse_expression_before_block()?;
                if filter.is_some() {
                    let diag = match polarity {
                        ForGuardPolarity::While => DiagnosticId::ForLoopWhileAfterFilter,
                        ForGuardPolarity::Until => DiagnosticId::ForLoopUntilAfterFilter,
                    };
                    self.errors
                        .push(ParseError::from_id(diag, ParseErrorKind::Expected, kw_span));
                } else if let Some(existing) = &guard {
                    let diag = match (existing.polarity, polarity) {
                        (ForGuardPolarity::While, ForGuardPolarity::While) => {
                            DiagnosticId::ForLoopDuplicateWhile
                        }
                        (ForGuardPolarity::Until, ForGuardPolarity::Until) => {
                            DiagnosticId::ForLoopDuplicateUntil
                        }
                        (ForGuardPolarity::While, ForGuardPolarity::Until)
                        | (ForGuardPolarity::Until, ForGuardPolarity::While) => {
                            DiagnosticId::ForLoopMixedTerminationGuards
                        }
                    };
                    self.errors
                        .push(ParseError::from_id(diag, ParseErrorKind::Expected, kw_span));
                } else {
                    guard = Some(ForGuard { polarity, cond });
                }
            } else if self.eat_keyword_ident(TokenKind::Si) {
                let kw_span = self.previous_span();
                let cond = self.parse_expression_before_block()?;
                if filter.is_some() {
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::ForLoopDuplicateFilter,
                        ParseErrorKind::Expected,
                        kw_span,
                    ));
                } else {
                    filter = Some(cond);
                }
            } else {
                break;
            }
        }
        Ok((guard, filter))
    }

    /// Parse zero or more `si <cond>` filter guards after reduction binders.
    ///
    /// Also detects and refuses `donec` (`until`) and `dum` (`while`) on reduction heads
    /// with named diagnostics.
    pub(super) fn parse_loop_filters(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut filters = Vec::new();
        loop {
            if self.eat_keyword_ident(TokenKind::Si) {
                filters.push(self.parse_expression_before_block()?);
            } else if self.is_keyword_key(radix_lexer::KeywordId::Donec) {
                let kw_span = self.current_span();
                self.advance();
                self.parse_expression_before_block()?;
                self.errors.push(ParseError::from_id(
                    DiagnosticId::ReduceUntilRefused,
                    ParseErrorKind::Expected,
                    kw_span,
                ));
            } else if self.is_keyword_key(radix_lexer::KeywordId::Dum) {
                let kw_span = self.current_span();
                self.advance();
                self.parse_expression_before_block()?;
                self.errors.push(ParseError::from_id(
                    DiagnosticId::ReduceWhileRefused,
                    ParseErrorKind::Expected,
                    kw_span,
                ));
            } else {
                break;
            }
        }
        Ok(filters)
    }

    /// Parse the loop's comma-separated source clauses and optional coordinate clause.
    pub(super) fn parse_loop_clauses(
        &mut self,
        allow_labeled_apud: bool,
    ) -> Result<LoopClauses, ParseError> {
        let mut clauses = Vec::new();
        let de_mode = self.check_keyword_ident(TokenKind::De);
        if de_mode {
            self.advance_keyword();
            let source = self.parse_for_source()?;
            clauses.push(ForClause {
                mode: ForMode::Ref,
                sources: vec![source],
            });
            if self.check(&TokenKind::Comma) {
                return Err(ParseError::from_id(
                    DiagnosticId::ForLoopFromCommaClause,
                    ParseErrorKind::Expected,
                    self.current_span(),
                ));
            }
        } else {
            loop {
                let unbounded_range_clause = self.check(&TokenKind::Infinity);
                let implied_range_clause = !unbounded_range_clause
                    && (self.check_keyword_ident(TokenKind::Ante)
                        || self.check_keyword_ident(TokenKind::Usque));
                let reverse_range_clause =
                    !unbounded_range_clause && !implied_range_clause && self.starts_reverse_range();
                let mode = if unbounded_range_clause || implied_range_clause || reverse_range_clause
                {
                    ForMode::Range
                } else if self.eat_keyword_ident(TokenKind::Ex) {
                    ForMode::From
                } else if self.eat_identifier_text(radix_lexer::KeywordId::Ab) {
                    ForMode::Range
                } else if self.check_keyword_ident(TokenKind::De) {
                    return Err(ParseError::from_id(
                        DiagnosticId::ForLoopFromCommaClause,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                } else if clauses.is_empty() {
                    return Err(self.expected_statement_error(DiagnosticId::ForLoopMode));
                } else {
                    return Err(ParseError::from_id(
                        DiagnosticId::ForLoopBareCommaSource,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    ));
                };
                if let Some(error) = self.retired_lockstep_and(0, false) {
                    return Err(error);
                }
                let first_source = if unbounded_range_clause {
                    self.with_block_brace_barred(|p| p.parse_unbounded_range(false))?
                } else if implied_range_clause {
                    self.with_block_brace_barred(|p| p.parse_implied_range(false))?
                } else if reverse_range_clause {
                    self.with_block_brace_barred(|p| p.parse_reverse_range(false))?
                } else {
                    self.parse_for_source_for_mode(mode)?
                };
                let mut sources = vec![first_source];
                while self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                    let source = if self.check_keyword_ident(TokenKind::Ante)
                        || self.check_keyword_ident(TokenKind::Usque)
                    {
                        self.with_block_brace_barred(|p| p.parse_implied_range(false))?
                    } else if self.starts_reverse_range() {
                        self.with_block_brace_barred(|p| p.parse_reverse_range(false))?
                    } else {
                        self.parse_for_source_for_mode(mode)?
                    };
                    sources.push(source);
                }
                clauses.push(ForClause { mode, sources });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        // Sort/reduction bodies cannot steal the loop's mutability marker and
        // binder. The source barrier itself is installed one expression at a
        // time by `parse_itera_source`.
        let sort_scope = self.sort_body_barred_at;
        self.sort_body_barred_at = Some(self.expression_contexts.saturating_add(1));
        let apud_result = if self.eat_keyword_ident(TokenKind::Apud) {
            if allow_labeled_apud {
                self.parse_labeled_coordinate_clause()
            } else {
                self.parse_coordinate_clause().map(|coords| {
                    coords
                        .into_iter()
                        .map(|binding| CoordinateBinding {
                            label: None,
                            binding,
                        })
                        .collect()
                })
            }
        } else {
            Ok(Vec::new())
        };
        self.sort_body_barred_at = sort_scope;
        let apud_flat = apud_result?;
        let apud = if clauses.len() <= 1 {
            vec![apud_flat]
        } else if apud_flat.len() == clauses.len() {
            apud_flat.into_iter().map(|name| vec![name]).collect()
        } else if apud_flat.is_empty() {
            vec![Vec::new(); clauses.len()]
        } else {
            let mut groups = vec![Vec::new(); clauses.len()];
            groups[0] = apud_flat;
            groups
        };
        Ok(LoopClauses {
            clauses,
            apud,
            de_mode,
        })
    }

    /// Parse the binder series after the optional `filum` marker.
    pub(super) fn parse_loop_binders(
        &mut self,
        clauses: &[ForClause],
        de_mode: bool,
    ) -> Result<LoopBinders, ParseError> {
        let mutability_span = self.current_span();
        let has_mutability_word = matches!(
            self.peek().kind,
            TokenKind::Ident(_) | TokenKind::Fixum | TokenKind::De
        ) && (self.check_keyword_ident(TokenKind::Sit)
            || self.check_keyword_ident(TokenKind::Varia)
            || self.check_keyword_ident(TokenKind::Fixum)
            || self.check_keyword_ident(TokenKind::De));
        let no_binder = self.check(&TokenKind::LBrace)
            || self.check_keyword_ident(TokenKind::Ergo)
            || self.check(&TokenKind::Therefore)
            || self.is_keyword_key(radix_lexer::KeywordId::Donec)
            || self.is_keyword_key(radix_lexer::KeywordId::Dum)
            || self.check_keyword_ident(TokenKind::Si);
        let (mutability, bindings, conversions) = if no_binder {
            let bindings: Vec<Vec<BindingPattern>> = clauses
                .iter()
                .map(|clause| {
                    clause
                        .sources
                        .iter()
                        .map(|source| BindingPattern::NameHole(source.span))
                        .collect()
                })
                .collect();
            let conversions: Vec<Vec<Option<ConversionTail>>> = bindings
                .iter()
                .map(|group| (0..group.len()).map(|_| None).collect())
                .collect();
            (AstMutability::Immutable, bindings, conversions)
        } else {
            if !has_mutability_word {
                return Err(ParseError::from_id(
                    DiagnosticId::ForLoopBinderIntroducerRequired,
                    ParseErrorKind::Expected,
                    mutability_span,
                ));
            }
            let mutability = self.parse_binder_mutability()?;
            let mutability = if matches!(mutability, AstMutability::Immutable)
                && self.keyword_surface(radix_lexer::KeywordId::Sit)
                    != radix_lexer::KeywordId::Sit.canonical_key()
                && self.eat_keyword_ident(TokenKind::Varia)
            {
                AstMutability::Mutable
            } else {
                mutability
            };
            if de_mode && matches!(mutability, AstMutability::Mutable) {
                return Err(ParseError::from_id(
                    DiagnosticId::ForLoopFromRequiresConst,
                    ParseErrorKind::Expected,
                    mutability_span,
                )
                .with_arg("expected", "the fixed form `sit`"));
            }

            let mut binder_groups = Vec::new();
            let mut conversion_groups: Vec<Vec<Option<ConversionTail>>> = Vec::new();
            loop {
                let mut group = Vec::new();
                let mut tails: Vec<Option<ConversionTail>> = Vec::new();
                loop {
                    let binding = self.parse_for_binding()?;
                    let tail = if self.check(&TokenKind::Conversio) {
                        match &binding {
                            BindingPattern::Ident(_) => {
                                let arrow_span = self.current_span();
                                self.advance();
                                // The recovery is parsed without opening an expression
                                // context; reserve empty braces for this loop's body.
                                let previous_sort_bar = self.sort_body_barred_at;
                                self.sort_body_barred_at = Some(self.expression_contexts);
                                let tail = self.with_block_brace_barred(|p| {
                                    p.parse_conversion_tail(arrow_span)
                                });
                                self.sort_body_barred_at = previous_sort_bar;
                                Some(tail?)
                            }
                            _ => {
                                return Err(ParseError::from_id(
                                    DiagnosticId::ForLoopBinderConversionRequiresName,
                                    ParseErrorKind::Expected,
                                    self.current_span(),
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    tails.push(tail);
                    group.push(binding);
                    if !self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                        break;
                    }
                }
                binder_groups.push(group);
                conversion_groups.push(tails);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            (mutability, binder_groups, conversion_groups)
        };

        if mutability == AstMutability::Mutable
            && let Some(span) = bindings.iter().flatten().find_map(|binding| match binding {
                BindingPattern::NameHole(span) => Some(*span),
                _ => None,
            })
        {
            return Err(Self::name_hole_writable_error(
                span,
                &self.keyword_surface(radix_lexer::KeywordId::Varia),
            ));
        }
        Ok(LoopBinders {
            mutability,
            bindings,
            conversions,
        })
    }

    /// In itera heads a top-level `_` is not a binder: the head may omit the
    /// binder entirely (`PARSE001 underscore_name_refused`). Wildcards remain
    /// valid inside array and object binder patterns.
    fn parse_for_binding(&mut self) -> Result<BindingPattern, ParseError> {
        if let TokenKind::Underscore(_) = self.peek().kind {
            let span = self.advance().span;
            return Err(Self::underscore_name_error(span));
        }
        self.parse_binding_pattern()
    }

    /// Parse one source while holding sort/reduction bodies, lockstep joins, and
    /// empty-brace loop bodies for the enclosing clause. Parentheses enter a
    /// deeper expression context where those forms remain unrestricted.
    fn parse_for_source(&mut self) -> Result<Expr, ParseError> {
        let previous_sort_bar = self.sort_body_barred_at;
        let barrier = self.expression_contexts.saturating_add(1);
        self.sort_body_barred_at = Some(barrier);
        let result = self.parse_expression_before_block();
        self.sort_body_barred_at = previous_sort_bar;
        result
    }

    /// Parse one loop source for `mode`, recognizing explicitly specialized
    /// computational space references (`Pixels<size N>`, `pkg.Pixels<size 2>`)
    /// in `ForMode::From` heads without claiming a trailing `{ ... }` body or
    /// generic calls (`foo<T>(x)`).
    fn parse_for_source_for_mode(&mut self, mode: ForMode) -> Result<Expr, ParseError> {
        if matches!(mode, ForMode::From)
            && let Some(expr) = self.try_parse_space_specialize_source()
        {
            return Ok(expr);
        }
        self.parse_for_source()
    }

    fn try_parse_space_specialize_source(&mut self) -> Option<Expr> {
        if !matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag) {
            return None;
        }
        let checkpoint = self.checkpoint();
        let error_count = self.errors.len();
        let start = self.current_span();
        let first = match self.parse_ident() {
            Ok(seg) => seg,
            Err(_) => {
                self.restore(checkpoint);
                return None;
            }
        };
        let mut path = vec![first];
        while self.eat(&TokenKind::Dot) {
            match self.parse_ident() {
                Ok(seg) => path.push(seg),
                Err(_) => {
                    self.restore(checkpoint);
                    return None;
                }
            }
        }
        // Keep `point<S>` and builtin constructor heads on their existing
        // disambiguation/error paths instead of claiming them as space sources.
        if path.len() == 1 {
            let head = path[0].name;
            let name = self.interner.resolve(head);
            let latin = self
                .reader_type_latin_keys
                .get(name)
                .map_or(name, String::as_str);
            if self.is_point_constructor_surface(head)
                || radix_types::BuiltinTypeHead::from_canonical_name(latin).is_some()
            {
                self.restore(checkpoint);
                return None;
            }
        }
        if !self.check(&TokenKind::LtAscii) {
            self.restore(checkpoint);
            return None;
        }
        let base_span = start.merge(self.previous_span());
        let args = match self.parse_space_type_arguments() {
            Ok(args) if self.errors.len() == error_count => args,
            _ => {
                self.restore(checkpoint);
                return None;
            }
        };
        let has_space_family_arg = args.iter().any(|arg| {
            matches!(arg, radix_syntax::GenericArgExpr::Size(_))
                || matches!(
                    arg,
                    radix_syntax::GenericArgExpr::Type(ty)
                        if matches!(ty.kind, radix_syntax::TypeExprKind::Point(..))
                )
        });
        let mut space = SpaceExpr {
            kind: SpaceExprKind::Specialize {
                base: Box::new(SpaceExpr {
                    kind: SpaceExprKind::Named(path),
                    span: base_span,
                }),
                args,
            },
            span: start.merge(self.previous_span()),
        };
        if has_space_family_arg
            && !self.raw_newline_before_next_word()
            && self.eat(&TokenKind::LParen)
        {
            let mut value_args = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.is_at_end() {
                match self.parse_expression() {
                    Ok(arg) => value_args.push(arg),
                    Err(_) => {
                        self.restore(checkpoint);
                        return None;
                    }
                }
                match self.consume_item_separator(&TokenKind::RParen, "call_arguments") {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(_) => {
                        self.restore(checkpoint);
                        return None;
                    }
                }
            }
            if self
                .expect_issue(&TokenKind::RParen, DiagnosticId::CallArgumentsEnd)
                .is_err()
                || self.errors.len() != error_count
                || !self.at_for_source_terminator()
            {
                self.restore(checkpoint);
                return None;
            }
            space = SpaceExpr {
                kind: SpaceExprKind::Apply {
                    base: Box::new(space),
                    args: radix_syntax::SpaceArguments(std::sync::Arc::new(value_args)),
                },
                span: start.merge(self.previous_span()),
            };
        } else if !self.at_for_source_terminator() {
            self.restore(checkpoint);
            return None;
        }
        let span = space.span;
        Some(Expr {
            id: self.next_id(),
            kind: ExprKind::SpaceSpecialize(Box::new(space)),
            span,
        })
    }

    fn at_for_source_terminator(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Comma
                | TokenKind::LBrace
                | TokenKind::Therefore
                | TokenKind::Eof
                | TokenKind::Fixum
                | TokenKind::De
        ) || self.check_keyword_ident(TokenKind::Apud)
            || self.is_keyword_key(radix_lexer::KeywordId::Filum)
            || self.check_keyword_ident(TokenKind::Sit)
            || self.check_keyword_ident(TokenKind::Varia)
            || self.check_keyword_ident(TokenKind::Ergo)
            || self.is_keyword_key(radix_lexer::KeywordId::Dum)
            || self.is_keyword_key(radix_lexer::KeywordId::Donec)
            || self.check_keyword_ident(TokenKind::Si)
            || self.is_keyword_key(radix_lexer::KeywordId::Cum)
            || self.is_keyword_key(radix_lexer::KeywordId::Fer)
    }

    /// Parse a nonempty bracketed coordinate list after `apud` has been consumed.
    ///
    /// Shared with expression constructs. Preserves source order without checking name
    /// uniqueness or rank agreement; a missing name or closing bracket returns an error.
    /// A comma always requires another name, so a trailing comma is not accepted.
    pub(super) fn parse_coordinate_clause(&mut self) -> Result<Vec<Ident>, ParseError> {
        self.expect_issue(&TokenKind::LBracket, DiagnosticId::ApudCoordinatesStart)?;

        let mut coordinates = vec![self.parse_ident()?];
        while self.eat(&TokenKind::Comma) {
            coordinates.push(self.parse_ident()?);
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ApudCoordinatesEnd)?;
        Ok(coordinates)
    }

    /// Parse a nonempty bracketed coordinate list that allows `label: binding`
    /// slots after `apud` has been consumed. Restricted to data traversal heads
    /// (`itera` and `mapa`); control targets, reductions, and scans continue to
    /// call [`Self::parse_coordinate_clause`].
    pub(super) fn parse_labeled_coordinate_clause(
        &mut self,
    ) -> Result<Vec<CoordinateBinding>, ParseError> {
        self.expect_issue(&TokenKind::LBracket, DiagnosticId::ApudCoordinatesStart)?;

        let mut coordinates = vec![self.parse_labeled_coordinate_item()?];
        while self.eat(&TokenKind::Comma) {
            coordinates.push(self.parse_labeled_coordinate_item()?);
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::ApudCoordinatesEnd)?;
        Ok(coordinates)
    }

    fn parse_labeled_coordinate_item(&mut self) -> Result<CoordinateBinding, ParseError> {
        let first = self.parse_ident()?;
        if self.eat(&TokenKind::Colon) {
            let binding = self.parse_ident()?;
            Ok(CoordinateBinding {
                label: Some(first),
                binding,
            })
        } else {
            Ok(CoordinateBinding {
                label: None,
                binding: first,
            })
        }
    }

    // PATTERN MATCHING AND DISPATCH

    /// Parse value-based `elige` dispatch.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// elige-stmt := `elige` expr '{' casu-case* [ceterum-default] '}' [`cape` ident block]
    /// casu-case := `casu` expr (',' expr)* if-body
    /// ceterum-default := `ceterum` if-body
    /// ```
    ///
    /// `elige` cases are expressions, not patterns. Keeping this separate from
    /// `discerne` prevents destructuring-only syntax from leaking into value
    /// dispatch. Cases remain in source order; an empty case list is allowed and
    /// `default = None` means no authored `ceterum`. The default must be last because
    /// parsing then requires `}`. Missing bodies, closers, or arm introducers fail.
    pub(super) fn parse_switch_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Elige)?;

        let expr = Box::new(self.parse_expression_before_block()?);

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::SwitchBodyStart)?;

        let mut cases = Vec::new();
        let mut default = None;

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Casu) {
                let start = self.current_span();
                let mut values = vec![self.parse_expression_before_block()?];
                while self.eat(&TokenKind::Comma) {
                    values.push(self.parse_expression_before_block()?);
                }
                let body = self.parse_then_body()?;
                let span = start.merge(self.previous_span());
                cases.push(SwitchCase { values, body, span });
            } else if self.eat_keyword_ident(TokenKind::Ceterum) {
                let start = self.current_span();
                let body = self.parse_then_body()?;
                let span = start.merge(self.previous_span());
                default = Some(DefaultCase { body, span });
                break;
            } else {
                return Err(self.invalid_match_arm_error());
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::SwitchBodyEnd)?;

        let catch = self.try_parse_catch_stmt()?;

        Ok(StmtKind::Switch(SwitchStmt {
            expr,
            cases,
            default,
            catch,
        }))
    }

    /// Parse pattern-based `discerne` dispatch.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// discerne-stmt := `discerne` [omnia-marker] subject-path (`cum` subject-path)*
    ///                  '{' arm* [ceterum-default] '}'
    /// subject-path := ident ('.' ident)*
    /// arm := `casu` pattern (`cum` pattern)* if-body
    /// ceterum-default := `ceterum` if-body
    /// ```
    ///
    /// `omnia` is the exhaustive marker only where a subject path follows it
    /// (`discerne omnia a cum b`); before `{`, `.` or the separator it is the
    /// first subject, because keywords are contextual and a binding may be
    /// named like one. `omnia` is only recorded here; later phases own the
    /// exhaustive-coverage check because they know the subject types and
    /// variant sets. A comma between subjects, and a subject that is not a
    /// path, are named migration diagnostics. Subjects are nonempty, but arms may be
    /// empty; `default = None` means no authored default. This form has no catch tail.
    /// Missing arm bodies or delimiters return errors; migrated subjects are retained
    /// with accumulated diagnostics for recovery, not certified as valid paths.
    pub(super) fn parse_match_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Discerne)?;

        let exhaustive = self.eat_match_exhaustive_marker();
        let subjects = self.parse_match_subjects()?;

        self.expect_issue(&TokenKind::LBrace, DiagnosticId::MatchBodyStart)?;

        let mut arms = Vec::new();
        let mut default = None;

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            if self.eat_keyword_ident(TokenKind::Casu) {
                let start = self.current_span();
                let patterns = self.parse_patterns()?;
                let body = self.parse_then_body()?;
                let span = start.merge(self.previous_span());
                arms.push(MatchArm {
                    patterns,
                    body,
                    span,
                });
            } else if self.eat_keyword_ident(TokenKind::Ceterum) {
                let start = self.current_span();
                let body = self.parse_then_body()?;
                let span = start.merge(self.previous_span());
                default = Some(DefaultCase { body, span });
                break;
            } else {
                return Err(self.invalid_match_arm_error());
            }
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::MatchBodyEnd)?;

        Ok(StmtKind::Match(MatchStmt {
            exhaustive,
            subjects,
            arms,
            default,
        }))
    }

    /// Claim `omnia` only when another subject word follows; otherwise leave it as a name.
    fn eat_match_exhaustive_marker(&mut self) -> bool {
        if !self.check_keyword_ident(TokenKind::Omnia) {
            return false;
        }
        let next_is_subject_word =
            matches!(self.peek_at(1).kind, TokenKind::Ident(_) | TokenKind::Tag);
        let subject_follows = if !next_is_subject_word {
            false
        } else if self.is_keyword_key_at(1, radix_lexer::KeywordId::Cum) {
            // `discerne omnia cum other` matches subjects `omnia` and `other`, whereas
            // `discerne omnia cum { ... }`, `discerne omnia cum.x { ... }`,
            // `discerne omnia cum, b { ... }`, and `discerne omnia cum cum other { ... }`
            // use `omnia` as the exhaustive marker and `cum` as the first subject name.
            matches!(
                self.peek_at(2).kind,
                TokenKind::LBrace | TokenKind::Dot | TokenKind::Comma
            ) || (self.is_keyword_key_at(2, radix_lexer::KeywordId::Cum)
                && matches!(self.peek_at(3).kind, TokenKind::Ident(_) | TokenKind::Tag))
        } else {
            true
        };
        if subject_follows {
            self.advance();
        }
        subject_follows
    }

    /// Parse the `cum`-separated subject list of a `discerne` header.
    ///
    /// A comma is the retired separator: it is reported once for the header
    /// and read as `cum`, so the rest of the header parses without a cascade.
    fn parse_match_subjects(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut subjects = Vec::new();
        let mut comma_reported = false;
        loop {
            subjects.push(self.parse_match_subject()?);
            if self.eat_identifier_text(radix_lexer::KeywordId::Cum) {
                continue;
            }
            if self.eat(&TokenKind::Comma) {
                if !comma_reported {
                    comma_reported = true;
                    self.errors.push(ParseError::from_id(
                        DiagnosticId::MatchSubjectCommaRetired,
                        ParseErrorKind::StatementInvalid,
                        self.previous_span(),
                    ));
                }
                if self.check(&TokenKind::LBrace) {
                    break;
                }
                continue;
            }
            break;
        }
        Ok(subjects)
    }

    /// Parse one subject: a name or member path (`ego` included), never an
    /// expression. Anything else is parsed as an expression for recovery and
    /// reported as `discerne_subject_not_path`.
    fn parse_match_subject(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let checkpoint = self.checkpoint();
        if self.at_subject_path_start() {
            let path = self.parse_subject_path()?;
            if self.check(&TokenKind::LBrace)
                || self.check(&TokenKind::Comma)
                || self.is_keyword_key(radix_lexer::KeywordId::Cum)
            {
                return Ok(path);
            }
            self.restore(checkpoint);
        }
        let expr = self.parse_expression_before_block()?;
        self.errors.push(ParseError::from_id(
            DiagnosticId::MatchSubjectNotPath,
            ParseErrorKind::StatementInvalid,
            start.merge(expr.span),
        ));
        Ok(expr)
    }

    /// Whether the current word can begin a subject path. The null and bool
    /// keyword literals are values, not names.
    fn at_subject_path_start(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && !self.check_keyword_ident(TokenKind::Verum)
            && !self.check_keyword_ident(TokenKind::Falsum)
            && !self.check_keyword_ident(TokenKind::Nulla)
            && !self.check_keyword_ident(TokenKind::Tacet)
    }

    /// Parse `ident ('.' ident)*` into the expression kinds the expression
    /// parser builds for the same text.
    fn parse_subject_path(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut path = if self.check_keyword_ident(TokenKind::Ego) {
            let ident = self.parse_ident()?;
            Expr {
                id: self.next_id(),
                span: ident.span,
                kind: ExprKind::Self_(ident),
            }
        } else {
            let ident = self.parse_ident()?;
            Expr {
                id: self.next_id(),
                kind: ExprKind::Ident(ident),
                span: start.merge(self.previous_span()),
            }
        };
        while self.check(&TokenKind::Dot) {
            self.advance();
            let member = self.parse_member_ident()?;
            path = Expr {
                id: self.next_id(),
                kind: ExprKind::Member(MemberExpr {
                    size_projection: None,
                    object: Box::new(path),
                    member,
                }),
                span: start.merge(self.previous_span()),
            };
        }
        Ok(path)
    }

    /// Name both legal dispatch-arm introducers at the current token without consuming it.
    fn invalid_match_arm_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::CaseArmInvalid,
            ParseErrorKind::CasuArmInvalid,
            self.current_span(),
        )
        .with_arg("casu", self.keyword_surface(radix_lexer::KeywordId::Casu))
        .with_arg(
            "ceterum",
            self.keyword_surface(radix_lexer::KeywordId::Ceterum),
        )
    }

    /// Parse `custodi`.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// custodi-stmt := `custodi` '{' (`si` expr if-body)* '}'
    /// ```
    ///
    /// Clauses retain source order. The loop also accepts an empty body; nonempty
    /// coverage is not established here. Missing `si`, conditions, bodies, or `}` fail.
    pub(super) fn parse_guard_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Custodi)?;
        self.expect_issue(&TokenKind::LBrace, DiagnosticId::GuardBodyStart)?;

        let mut clauses = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            self.expect_keyword_ident(TokenKind::Si)?;
            let start = self.current_span();
            let cond = Box::new(self.parse_expression_before_block()?);
            let body = self.parse_then_body()?;
            let span = start.merge(self.previous_span());
            clauses.push(GuardClause { cond, body, span });
        }

        self.expect_issue(&TokenKind::RBrace, DiagnosticId::GuardBodyEnd)?;

        Ok(StmtKind::Guard(GuardStmt { clauses }))
    }

    /// Parse `fac`, the canonical block form for do/try-style execution.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// fac-stmt := `fac` fac_modifier* block [`cape` ident block]
    /// ```
    pub(super) fn parse_do_stmt(&mut self) -> Result<StmtKind, ParseError> {
        Ok(StmtKind::Do(self.parse_do_construct()?))
    }

    /// Parse the shared `fac` block at its keyword for a statement or closure body.
    ///
    /// # Errors
    ///
    /// Rejects repeated disciplines, multiple runtime modifiers, and malformed blocks or catches.
    pub(super) fn parse_do_construct(&mut self) -> Result<DoStmt, ParseError> {
        self.expect_keyword_ident(TokenKind::Fac)?;

        let mut modifiers = FacModifiers::default();
        loop {
            let word = [
                TokenKind::Omnia,
                TokenKind::Gregatim,
                TokenKind::Machina,
                TokenKind::Idonea,
                TokenKind::Purus,
                TokenKind::Immutata,
                TokenKind::Generis,
            ]
            .into_iter()
            .find(|word| self.check_keyword_ident(word.clone()));
            let Some(word) = word else { break };
            if !modifiers.add(word.clone()) {
                return Err(ParseError::from_id(
                    DiagnosticId::DoModifierRedundant,
                    ParseErrorKind::StatementInvalid,
                    self.current_span(),
                ));
            }
            self.eat_keyword_ident(word);
        }
        let body = self.parse_block()?;
        let catch = self.try_parse_catch_stmt()?;

        Ok(DoStmt {
            modifier: modifiers.runtime,
            discipline: modifiers.discipline,
            body,
            catch,
        })
    }

    // TRANSFER STATEMENTS

    /// Parse `redde`, `redde filum`, or `redde exspecta`.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// redde-stmt := `redde` (`filum` [`expr`] | `exspecta` `expr` | [`expr`])
    /// ```
    ///
    /// The value must start on the statement's line. A newline ends a bare
    /// return (or a bare thread return), so a following statement cannot be
    /// swallowed as its payload. `value = None` means no authored return value,
    /// including before EOF, `}`, or `;`; no terminator is consumed by this helper.
    /// A present but malformed expression fails. Return-context legality is checked later.
    pub(super) fn parse_return_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Redde)?;

        if !self.raw_newline_before_next_word()
            && matches!(
                self.peek().kind,
                TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(radix_lexer::KeywordId::Filum)
            )
        {
            self.advance();
            let value = if !self.is_at_end()
                && !self.check(&TokenKind::RBrace)
                && !self.check(&TokenKind::Semicolon)
                && !self.raw_newline_before_next_word()
            {
                Some(Box::new(self.parse_expression()?))
            } else {
                None
            };
            return Ok(StmtKind::ReturnThread(ReturnThreadStmt { value }));
        }

        if !self.raw_newline_before_next_word() && self.check_keyword_ident(TokenKind::Exspecta) {
            self.advance();
            let future = Box::new(self.parse_await_promise()?);
            let span = start.merge(self.previous_span());
            return Ok(StmtKind::ReturnAwait(ReturnAwaitStmt { future, span }));
        }

        let value = if !self.is_at_end()
            && !self.check(&TokenKind::RBrace)
            && !self.check(&TokenKind::Semicolon)
            && !self.raw_newline_before_next_word()
        {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };

        Ok(StmtKind::Return(ReturnStmt { value }))
    }

    /// Parse `rumpe` (loop break).
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// rumpe-stmt := `rumpe` [NO_NEWLINE apud-clause]
    /// ```
    ///
    /// Keeps the keyword's byte span (extended through `]` when targeted); no
    /// enclosing-loop or target-resolution check occurs here.
    /// Returns an error if the expected introducer is absent or the coordinate clause is malformed.
    pub(super) fn parse_break_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Rumpe)?;
        let (target, span) =
            if !self.raw_newline_before_next_word() && self.eat_keyword_ident(TokenKind::Apud) {
                let coordinates = self.parse_coordinate_clause()?;
                (Some(coordinates), start.merge(self.previous_span()))
            } else {
                (None, start)
            };
        Ok(StmtKind::Break(BreakStmt { span, target }))
    }

    /// Parse `perge` (loop continue).
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// perge-stmt := `perge` [NO_NEWLINE apud-clause]
    /// ```
    ///
    /// Keeps the keyword's byte span (extended through `]` when targeted); no
    /// enclosing-loop or target-resolution check occurs here.
    /// Returns an error if the expected introducer is absent or the coordinate clause is malformed.
    pub(super) fn parse_continue_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Perge)?;
        let (target, span) =
            if !self.raw_newline_before_next_word() && self.eat_keyword_ident(TokenKind::Apud) {
                let coordinates = self.parse_coordinate_clause()?;
                (Some(coordinates), start.merge(self.previous_span()))
            } else {
                (None, start)
            };
        Ok(StmtKind::Continue(ContinueStmt { span, target }))
    }

    /// Parse `cede value` as a yield statement.
    ///
    /// The AST keeps an `ExprKind::Yield` carrier so HIR lowering can
    /// produce the canonical `Yield` operation, but expression parsing no longer
    /// accepts `cede` in initializer, argument, or return-value positions. Allocates an
    /// expression ID for that carrier; the outer statement ID belongs to `parse_stmt`.
    /// Missing or malformed yield values return an error; generator legality is later.
    pub(super) fn parse_yield_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Cede)?;
        // `cede exspecta future` awaits the promise and yields its resolved
        // value (operator ruling 2026-12-04): a statement-boundary await form
        // mirroring `redde exspecta`, never a nested sub-expression operator.
        if !self.raw_newline_before_next_word() && self.check_keyword_ident(TokenKind::Exspecta) {
            self.advance();
            let future = Box::new(self.parse_await_promise()?);
            let span = start.merge(self.previous_span());
            return Ok(StmtKind::YieldAwait(YieldAwaitStmt { future, span }));
        }
        let expr = self.parse_expression()?;
        let span = start.merge(expr.span);
        let id = self.next_id();
        Ok(StmtKind::Expr(ExprStmt {
            expr: Box::new(Expr {
                id,
                kind: ExprKind::Yield(YieldExpr {
                    expr: Box::new(expr),
                }),
                span,
            }),
        }))
    }

    /// Parse recoverable throw (`iace`).
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// iace-stmt := `iace` expr [`si` expr]
    /// ```
    ///
    /// The optional `si` guard is parser sugar. When a guard is present the
    /// parser desugars to a `si` block so downstream passes see a uniform
    /// conditional shape:
    ///
    /// ```text
    /// iace val          →  iace val               (unchanged)
    /// iace val si cond  desugars to  si cond { iace val }
    /// ```
    ///
    /// The synthetic inner statement gets a fresh parse-local ID and no annotations or
    /// trivia; the outer dispatcher retains the authored statement's attachments.
    /// A missing value or malformed same-line guard fails; error-channel typing is later.
    pub(super) fn parse_throw_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Iace)?;
        let value = Box::new(self.parse_expression()?);

        // Guard: only consume `si` when it directly follows the value
        // expression — no intervening newline trivia. A newline before
        // `si` means it is a new statement, not this statement's guard.
        if self.peek_raw_keyword_is(radix_lexer::KeywordId::Si) {
            self.advance();
            let guard = self.parse_expression()?;
            let inner_span = start.merge(value.span);
            let inner_id = self.next_id();
            let inner_stmt = Stmt {
                id: inner_id,
                kind: StmtKind::Throw(ThrowStmt { value }),
                span: inner_span,
                annotations: Vec::new(),
                leading_trivia: Vec::new(),
                trailing_comment: None,
            };
            let body = BlockStmt {
                statements: vec![inner_stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span: inner_span,
            };
            Ok(StmtKind::If(IfStmt {
                cond: Box::new(guard),
                then: IfBody::Block(body),
                catch: None,
                else_: None,
            }))
        } else {
            Ok(StmtKind::Throw(ThrowStmt { value }))
        }
    }

    /// Parse unrecoverable panic (`mori`).
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// mori-stmt := `mori` expr [`si` expr]
    /// ```
    ///
    /// The optional `si` guard is parser sugar. When a guard is present the
    /// parser desugars to a `si` block:
    ///
    /// ```text
    /// mori `"msg"`          →  mori `"msg"`             (unchanged)
    /// mori `"msg"` si cond  desugars to  si cond { mori `"msg"` }
    /// ```
    ///
    /// As for guarded `iace`, the synthetic inner statement has a fresh ID and empty
    /// attachments. Missing values or malformed same-line guards return a parse error;
    /// parsing this node does not itself panic or execute its payload.
    pub(super) fn parse_panic_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Mori)?;
        let value = Box::new(self.parse_expression()?);

        // Guard: only consume `si` when it directly follows the value
        // expression — no intervening newline trivia.
        if self.peek_raw_keyword_is(radix_lexer::KeywordId::Si) {
            self.advance();
            let guard = self.parse_expression()?;
            let inner_span = start.merge(value.span);
            let inner_id = self.next_id();
            let inner_stmt = Stmt {
                id: inner_id,
                kind: StmtKind::Panic(PanicStmt { value }),
                span: inner_span,
                annotations: Vec::new(),
                leading_trivia: Vec::new(),
                trailing_comment: None,
            };
            let body = BlockStmt {
                statements: vec![inner_stmt],
                end_trivia: Vec::new(),
                opener_comment: None,
                span: inner_span,
            };
            Ok(StmtKind::If(IfStmt {
                cond: Box::new(guard),
                then: IfBody::Block(body),
                catch: None,
                else_: None,
            }))
        } else {
            Ok(StmtKind::Panic(PanicStmt { value }))
        }
    }

    /// Parse a payload-free `tacet`, retaining the keyword's byte span.
    ///
    /// Fails only if the introducer is absent; contextual legality belongs to analysis.
    pub(super) fn parse_pass_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let span = self.current_span();
        self.expect_keyword_ident(TokenKind::Tacet)?;
        Ok(StmtKind::Pass(PassStmt { span }))
    }

    // ERROR HANDLING

    /// Parse `adfirma`.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// adfirma-stmt := `adfirma` expr ['mori' expr]
    /// ```
    ///
    /// `mori` (en `panic`) introduces the optional failure payload. Leftover
    /// `secus` / `else` on this statement is rejected — the particle names
    /// the action. A comma would collide with the grammar's homogeneous
    /// list separator. A string literal on the same line right after the
    /// condition is a message missing its `mori` particle; it is rejected
    /// rather than parsed as a separate statement that silently drops it. `message = None`
    /// means no authored failure payload. Malformed conditions or messages also fail;
    /// the parser records assertion syntax without evaluating it.
    pub(super) fn parse_assert_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Adfirma)?;

        let cond = Box::new(self.parse_expression()?);

        if self.check_keyword_ident(TokenKind::Secus) {
            return Err(self.expected_statement_error(DiagnosticId::AssertElseRejected));
        }

        if !self.raw_newline_before_next_word()
            && matches!(
                self.peek().kind,
                TokenKind::String(_) | TokenKind::AsciiString(_) | TokenKind::BacktickString(_)
            )
        {
            return Err(self.expected_statement_error(DiagnosticId::AssertMessageParticle));
        }

        let message = if self.eat_keyword_ident(TokenKind::Mori) {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };

        Ok(StmtKind::Assert(AssertStmt { cond, message }))
    }

    /// Parse `requirit` / `require`.
    ///
    /// `iace` payload typing and legal error channels are checked later. Missing conditions,
    /// particles, or error expressions return a parse error.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// requirit-stmt := `requirit` expr 'iace' expr
    /// ```
    ///
    /// The `iace` particle (en `throw`) names the recoverable action. The
    /// error expression is mandatory — the guard always names its payload.
    /// Leftover `secus` / `else` is rejected. Lowering desugars the node to
    /// `si non (cond) { iace err }`.
    pub(super) fn parse_require_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Requirit)?;

        let cond = Box::new(self.parse_expression()?);

        if self.check_keyword_ident(TokenKind::Secus) {
            return Err(self.expected_statement_error(DiagnosticId::RequireElseRejected));
        }

        if !self.eat_keyword_ident(TokenKind::Iace) {
            return Err(self.expected_statement_error(DiagnosticId::RequireThrow));
        }

        let error = Box::new(self.parse_expression()?);

        Ok(StmtKind::Require(RequireStmt { cond, error }))
    }

    /// Parse `reice` / `reject`.
    ///
    /// `iace` payload typing and legal error channels are checked later. Missing conditions,
    /// particles, or error expressions return a parse error.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// reice-stmt := `reice` expr 'iace' expr
    /// ```
    ///
    /// The boolean opposite of `requirit`: fail when the condition holds.
    /// Same `iace` particle and mandatory error payload as `requirit`.
    /// Lowering desugars the node to `si (cond) { iace err }`.
    pub(super) fn parse_reject_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect_keyword_ident(TokenKind::Reice)?;

        let cond = Box::new(self.parse_expression()?);

        if self.check_keyword_ident(TokenKind::Secus) {
            return Err(self.expected_statement_error(DiagnosticId::RejectElseRejected));
        }

        if !self.eat_keyword_ident(TokenKind::Iace) {
            return Err(self.expected_statement_error(DiagnosticId::RejectThrow));
        }

        let error = Box::new(self.parse_expression()?);

        Ok(StmtKind::Reject(RejectStmt { cond, error }))
    }

    // I/O AND DEBUGGING

    /// FABER-2-SUNSET: remove this deprecated output-form recognizer in Faber 2.
    /// Parse `scribe` / `vide` / `mone` / `nota`.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// scribe-stmt := (`scribe`|`vide`|`mone`|`nota`) expr (',' expr)*
    /// ```
    ///
    /// Keeps a nonempty ordered argument list and the selected output kind. Parsing has
    /// no output side effect. The dispatcher leaves keyword-plus-`(` forms to user calls.
    /// Missing separators, trailing commas at statement boundaries, or invalid values fail.
    pub(super) fn parse_output_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let token = self.peek_at(0).clone();
        let kind = if self.eat_keyword_ident(TokenKind::Scribe) {
            OutputKind::Write
        } else if self.eat_keyword_ident(TokenKind::Vide) {
            OutputKind::Debug
        } else if self.eat_keyword_ident(TokenKind::Mone) {
            OutputKind::Warn
        } else if self.eat_keyword_ident(TokenKind::Nota) {
            OutputKind::Print
        } else {
            return Err(self.expected_issue_with_keywords(
                DiagnosticId::ExpectedWriteKeyword,
                self.current_span(),
                &[
                    radix_lexer::KeywordId::Scribe,
                    radix_lexer::KeywordId::Vide,
                    radix_lexer::KeywordId::Mone,
                    radix_lexer::KeywordId::Nota,
                ],
            ));
        };

        let TokenKind::Ident(name) = token.kind else {
            return Err(self.expected_issue_with_keywords(
                DiagnosticId::ExpectedWriteKeyword,
                token.span,
                &[
                    radix_lexer::KeywordId::Scribe,
                    radix_lexer::KeywordId::Vide,
                    radix_lexer::KeywordId::Mone,
                    radix_lexer::KeywordId::Nota,
                ],
            ));
        };
        let word = Ident {
            name,
            span: token.span,
        };
        let mut args = Vec::new();
        loop {
            args.push(self.parse_expression()?);
            if !self.consume_item_separator_to_boundary("scribe_arguments")? {
                break;
            }
        }

        Ok(StmtKind::Output(OutputStmt { word, kind, args }))
    }

    // SPECIAL STATEMENTS

    /// Parse `incipit` entry declarations.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// incipit-stmt := `incipit` [`argumenta` ident] [`fiet`] [`exitus` expr] block
    /// ```
    ///
    /// `incipit` records a synchronous entry; `fiet` after `argumenta` and before
    /// `exitus` marks the entry asynchronous. A `fiunt` generator posture is refused by name,
    /// because an entry completes once rather than streaming. `args` and `exitus` are `None`
    /// when their clauses are absent, and the body must be braced, not `ergo`. Missing clause
    /// payloads or the body fail; this helper does not enforce top-level placement,
    /// uniqueness, or the type of the exit expression.
    pub(super) fn parse_entry_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let keyword_async = if self.eat_keyword_ident(TokenKind::Incipit) {
            false
        } else {
            return Err(self.expected_issue_with_keywords(
                DiagnosticId::ExpectedMainKeyword,
                self.current_span(),
                &[radix_lexer::KeywordId::Incipit],
            ));
        };

        let args = if self.eat_keyword_ident(TokenKind::Argumenta) {
            Some(self.parse_ident()?)
        } else {
            None
        };

        let posture_async = if self.eat_keyword_ident(TokenKind::Fiet) {
            if self.at_generator_posture() {
                return Err(Self::generator_posture_refused(
                    DiagnosticId::EntryGeneratorRefused,
                    ParseErrorKind::StatementInvalid,
                    self.current_span(),
                ));
            }
            true
        } else if self.at_generator_posture() {
            return Err(Self::generator_posture_refused(
                DiagnosticId::EntryGeneratorRefused,
                ParseErrorKind::StatementInvalid,
                self.current_span(),
            ));
        } else {
            false
        };

        let exitus = if self.eat_keyword_ident(TokenKind::Exitus) {
            Some(Box::new(self.parse_expression_before_block()?))
        } else {
            None
        };

        let body = IfBody::Block(self.parse_block()?);

        Ok(StmtKind::Entry(EntryStmt {
            is_async: keyword_async || posture_async,
            body,
            args,
            exitus,
        }))
    }

    /// Whether the current word opens the retired `cura` allocator scope.
    ///
    /// The old statement shape was `cura STRING …`; only that shape is diagnosed, so `cura`
    /// stays an ordinary identifier everywhere else. Matching the canonical Latin
    /// spelling is deliberate: the keyword no longer has pack rows.
    pub(super) fn at_retired_cura_stmt(&self) -> bool {
        self.current_ident_is(RETIRED_CURA) && matches!(self.peek_at(1).kind, TokenKind::String(_))
    }

    /// Whether the current word is the retired `curata` function modifier.
    ///
    /// The old shape was `curata IDENT [ut IDENT]` after the parameter list,
    /// where no other identifier is legal.
    pub(super) fn at_retired_curata_modifier(&self) -> bool {
        self.current_ident_is(RETIRED_CURATA) && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
    }

    /// Compare the next non-trivia identifier's interned source spelling exactly.
    ///
    /// Does not canonicalize through the locale pack or consume input; non-identifiers fail.
    pub(super) fn current_ident_is(&self, text: &str) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(sym) if self.interner.resolve(sym) == text)
    }

    /// Build the removed-allocator diagnostic at the current token without consuming it.
    ///
    /// `keyword` is the retired source word selected by the caller's shape check.
    pub(super) fn allocator_surface_removed_error(&self, keyword: &'static str) -> ParseError {
        ParseError::from_id(
            DiagnosticId::AllocatorSurfaceRemoved,
            ParseErrorKind::Unexpected,
            self.current_span(),
        )
        .with_arg("keyword", keyword)
    }

    /// Consume statement-initial `ad` and always reject it in favor of expression syntax.
    ///
    /// The diagnostic points at the introducer rather than any route payload. This helper
    /// never produces a statement; it does not try to reinterpret or recover the route.
    pub(super) fn parse_route_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let keyword_span = self.current_span();
        self.expect_keyword_ident(TokenKind::Ad)?;
        Err(Self::invalid_statement_error_at(
            keyword_span,
            "ad",
            "ad 'route' (opener) ↦ T expression form",
        ))
    }

    /// Build the `ad`-specific rejection with a replacement form and caller-selected span.
    fn invalid_statement_error_at(
        span: Span,
        statement: &'static str,
        replacement: &'static str,
    ) -> ParseError {
        ParseError::from_id(
            DiagnosticId::AdExpressionOnly,
            ParseErrorKind::StatementInvalid,
            span,
        )
        .with_arg("statement", statement)
        .with_arg("replacement", replacement)
    }

    /// Parse `ex` destructuring.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// ex-stmt := `ex` expr (`sit`|`varia`) entry (',' entry)*
    /// entry := ident [alias] | `ceteri` ident
    /// alias := `ut` ident
    /// ```
    ///
    /// `ceteri` must be last and may be the only entry. `fields` can therefore be empty;
    /// `is_rest = None` means no rest binding, and each absent alias keeps the field name.
    /// Missing names/binders or a comma after rest fail. Source typing and duplicate field
    /// legality are not checked here; retired binder words recover with diagnostics.
    pub(super) fn parse_extract_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let start = self.current_span();
        self.expect_keyword_ident(TokenKind::Ex)?;

        let source = Box::new(self.parse_expression()?);

        let mutability = self.parse_binder_mutability()?;

        let mut fields = Vec::new();
        let mut rest = None;

        loop {
            if self.eat_keyword_ident(TokenKind::Ceteri) {
                if rest.is_some() {
                    return Err(self.expected_statement_error(DiagnosticId::DuplicateRestPattern));
                }
                rest = Some(self.parse_ident()?);
                self.reject_item_list_comma_after_last("extract_fields")?;
                break;
            }

            let name = self.parse_ident()?;
            let alias = if self.eat_keyword_ident(TokenKind::Ut) {
                Some(self.parse_ident()?)
            } else {
                None
            };
            fields.push(ExtractField { name, alias });

            if !self.consume_item_separator_to_boundary("extract_fields")? {
                break;
            }
        }

        let span = start.merge(self.previous_span());
        Ok(StmtKind::Extract(ExtractStmt {
            source,
            mutability,
            fields,
            is_rest: rest,
            span,
        }))
    }

    /// Parse a bare expression as a statement, or postfix increment/decrement.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// incDecStmt := place ('↑' | '↓')
    /// exprStmt   := expression
    /// ```
    ///
    /// Consumes at most one postfix update marker after the expression. The syntax parser
    /// does not establish that the target is an assignable place; analysis must do that.
    /// Expression errors propagate, and absence of an update marker is an ordinary `ExprStmt`.
    pub(super) fn parse_expr_stmt(&mut self) -> Result<StmtKind, ParseError> {
        let expr = self.parse_expression()?;
        // Adjacent bare expressions are not a single statement. In particular,
        // an identifier cannot act as a statement introducer for a condition.
        if matches!(expr.kind, ExprKind::Ident(_))
            && !self.raw_newline_before_next_word()
            && matches!(self.peek().kind, TokenKind::Ident(_))
        {
            return Err(ParseError::from_id(
                DiagnosticId::StatementInvalid,
                ParseErrorKind::StatementInvalid,
                self.current_span(),
            ));
        }
        match self.peek().kind {
            TokenKind::PostInc => {
                self.advance();
                Ok(StmtKind::IncDec(IncDecStmt {
                    target: Box::new(expr),
                    op: IncDecOp::Inc,
                }))
            }
            TokenKind::PostDec => {
                self.advance();
                Ok(StmtKind::IncDec(IncDecStmt {
                    target: Box::new(expr),
                    op: IncDecOp::Dec,
                }))
            }
            _ => Ok(StmtKind::Expr(ExprStmt {
                expr: Box::new(expr),
            })),
        }
    }

    /// Whether the cursor holds a binder-introducing word: `sit`/`varia`
    /// (en `let`/`mut`), or one of the two refused spellings (`fixum`, `de`).
    pub(super) fn binder_head_word_at(&self, offset: usize) -> bool {
        matches!(
            self.keyword_ident_at(offset),
            Some(TokenKind::Sit | TokenKind::Varia | TokenKind::Fixum | TokenKind::De)
        )
    }

    /// Parse the required binder word shared by iteration binders, `ex`
    /// destructuring, pattern bindings, and sort/reduce bodies.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// binder-word := `sit` | `varia`          (en `let` | `mut`)
    /// ```
    ///
    /// A binder names a value per iteration or match, so it is a write-once
    /// (`sit`) or re-assignable (`varia`) name. The retired `fixum` binder is
    /// `PARSE010 binder_fixum_retired` and `de` (`ref`) is `PARSE010
    /// ref_binder_refused`; both are recorded and read as an immutable binder
    /// so recovery resumes after the head.
    ///
    /// # Errors
    ///
    /// An absent or unrecognized binder word returns an error without consuming it.
    /// A recovered immutable result must still be accompanied by the accumulated errors.
    pub(super) fn parse_binder_mutability(&mut self) -> Result<AstMutability, ParseError> {
        if self.eat_keyword_ident(TokenKind::Sit) {
            return Ok(AstMutability::Immutable);
        }
        if self.eat_keyword_ident(TokenKind::Varia) {
            return Ok(AstMutability::Mutable);
        }
        let span = self.current_span();
        let id = match self.current_keyword_ident() {
            Some(TokenKind::Fixum) => DiagnosticId::BinderConstRetired,
            Some(TokenKind::De) => DiagnosticId::RefBinderRefused,
            _ => {
                let expected = format!(
                    "'{}' or '{}'",
                    self.keyword_surface(radix_lexer::KeywordId::Sit),
                    self.keyword_surface(radix_lexer::KeywordId::Varia)
                );
                return Err(self
                    .expected_statement_error(DiagnosticId::MutabilityMarker)
                    .with_arg("expected", expected));
            }
        };
        let keyword = self.current_word();
        self.advance();
        self.errors.push(
            ParseError::from_id(id, ParseErrorKind::DeclarationInvalid, span)
                .with_arg("keyword", keyword),
        );
        Ok(AstMutability::Immutable)
    }

    /// Build a statement expectation at the current token without changing parser state.
    fn expected_statement_error(&self, id: DiagnosticId) -> ParseError {
        if id == DiagnosticId::ForLoopMode
            && let Some(error) = self.wrong_locale_keyword_error(&[
                radix_lexer::KeywordId::Ex,
                radix_lexer::KeywordId::De,
                radix_lexer::KeywordId::Ab,
                radix_lexer::KeywordId::Retro,
                radix_lexer::KeywordId::Ante,
                radix_lexer::KeywordId::Usque,
            ])
        {
            return error;
        }
        Self::expected_statement_error_at(id, self.current_span())
    }

    /// Attach a stable diagnostic identity to a caller-selected expectation span.
    fn expected_statement_error_at(id: DiagnosticId, span: Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, span)
    }

    /// Try to parse an optional `cape` clause.
    ///
    /// Grammar (canonical spellings):
    ///
    /// ```text
    /// cape-clause := `cape` ident block
    /// ```
    ///
    /// Centralizing this grammar keeps catch binding and body spans consistent
    /// across branches, loops, and `fac`. `Ok(None)` consumes nothing when no catch keyword
    /// follows; once `cape` is consumed, a missing binding or braced body returns an error.
    /// The stored span starts at the binding, not at `cape`, and ends after the handler body.
    fn try_parse_catch_stmt(&mut self) -> Result<Option<CatchClause>, ParseError> {
        if !self.check_keyword_ident(TokenKind::Cape) {
            return Ok(None);
        }
        let leading_trivia = self.parse_leading_trivia();
        self.expect_keyword_ident(TokenKind::Cape)?;

        let start = self.current_span();
        let binding = self.parse_ident()?;
        let body = self.parse_block()?;
        let span = start.merge(self.previous_span());

        Ok(Some(CatchClause {
            leading_trivia: leading_trivia.into_boxed_slice(),
            binding,
            body,
            span,
        }))
    }
}

#[cfg(test)]
mod fac_modifier_state_test;
