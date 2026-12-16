//! Expression parsing from lexer tokens to untyped `radix_syntax` trees.
//!
//! Owns precedence, postfix chains, primary expressions, constructor disambiguation,
//! closure syntax, and the constant JSON island. `lib.rs` owns the shared `Parser`,
//! token navigation, resource budgets, node allocation, and statement recovery;
//! `types.rs` owns type and generic-argument grammar, while `stmt.rs` owns blocks,
//! statement-only forms, and shared collection clauses. Name resolution, AST-to-HIR
//! lowering, typechecking, and evaluation belong to `radix-semantic`, not this file.
//!
//! Entry points require an initialized `Parser` over an EOF-terminated lexer stream,
//! with its matching interner and reader keyword/type maps. Lookahead skips trivia;
//! a few contextual suffixes inspect raw newlines to avoid capturing the next statement.
//! Successful parses consume one expression or helper production and leave the caller's
//! delimiter or continuation unconsumed unless the helper explicitly owns it. Expressions carry
//! parser-local node IDs and source-byte spans; interned names and literal payloads
//! must travel with the same interner. No semantic type arena is required or produced.
//!
//! Precedence is encoded by calls from assignment down to primaries, with loops for
//! left-associative binary folds and postfix chains. Assignment recurses on its right
//! operand. The conditional tier parses the `ubi … ergo … secus …` prefix and the
//! retained `✓`/`✗` glyphs but rejects nested conditionals, using the parser's
//! conditional-ID side table. Construction forms preserve authored
//! type holes and literal-form markers for later checking rather than inferring types.
//!
//! Malformed syntax returns a structured `ParseError`; selected migration cases append
//! diagnostics and still construct a tree so recovery can continue. An `Ok` expression
//! alone therefore does not certify an error-free parse. Enclosing statement/program
//! parsers collect errors and synchronize. Depth and fold budgets fail closed through
//! the same error channel, and exhaustion stops further descent. Local speculation
//! restores position, node allocation, recorded errors, and conditional entries, but
//! does not undo interning; only a discarded `speculate` alternative also puts back
//! the fold count and budget state. Temporary expression-context and
//! conversion-postfix settings are restored on error as well as success. Parsing
//! constructs data only: even input, embed, and build-time forms
//! here do not read files, perform input, launch tools, or execute the source.
//!
//! The crate's `parse` and `parse_with_options` return the optional syntax program,
//! diagnostics, and interner. Follow `radix-semantic/src/lower/expr.rs` for AST-to-HIR
//! lowering and `radix-semantic/src/passes/typecheck/` for checks required before MIR
//! lowering or backend consumption.

#[path = "expr_closure.rs"]
mod closure;

use super::stmt::{LoopBinders, LoopClauses};
use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordOwner, KeywordScope, Span, Symbol, TokenKind, lookup_keyword_spec};
#[allow(clippy::wildcard_imports)]
use radix_syntax::*;
use std::collections::HashSet;

#[path = "expr_range.rs"]
mod range;

#[path = "expr_conditional.rs"]
mod conditional;

/// Internal method spelling used to carry the source-only `⊺` suffix through syntax.
///
/// Parser construction interns this name once; postfix parsing emits a member call
/// with no arguments. Semantic lowering preserves the marker and records the authored
/// glyph for presentation; typechecking validates operand shape and rewrites the
/// method to the transpose intrinsic. This is not a user-facing method declaration.
pub(super) const GLYPH_TRANSPOSE_METHOD: &str = "__faber_glyph_transpose";

/// Internal method spelling used to carry the source-only `ⅈ` suffix through syntax.
///
/// Parser construction interns this name once; postfix parsing emits a member call
/// with no arguments. Semantic lowering preserves the marker and records the authored
/// glyph for presentation; typechecking validates the operand and returns `complex<T>`,
/// and MIR lowering constructs the rotated complex value directly.
pub(super) const GLYPH_IMAGINARY_METHOD: &str = "__faber_glyph_imaginary";

/// Select which syntax node wraps a payload after a combined postfix token.
#[derive(Clone, Copy)]
enum PostfixFamily {
    /// A `?`-prefixed member, index, or call; null handling is checked later.
    Optional,
    /// A `!`-prefixed member, index, or call that asserts a non-null payload.
    NonNull,
}

/// Select the grammar after the already-recognized optional or non-null opener.
#[derive(Clone, Copy)]
enum PostfixPayload {
    /// A member name; there is no closing delimiter.
    Member,
    /// One expression followed by `]`.
    Index,
    /// An argument list followed by `)`; template labels are not admitted.
    Call,
}

// EXPRESSION ENTRY POINT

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
    pub(super) fn parse_expression(&mut self) -> Result<Expr, ParseError> {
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
    pub(super) fn parse_head_identifier_assignment(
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
    pub(super) fn parse_expression_before_block(&mut self) -> Result<Expr, ParseError> {
        let previous = self.block_brace_barred_at;
        self.block_brace_barred_at = Some(self.expression_contexts.saturating_add(1));
        let result = self.parse_expression();
        self.block_brace_barred_at = previous;
        result
    }

    /// Run a sub-parser (such as an implied range or conversion tail) at the
    /// current expression depth while reserving `{` for the enclosing block body.
    pub(super) fn with_block_brace_barred<T>(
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
    fn binary_expr(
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
    pub(super) fn parse_assignment(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_assignment_open()?;
        if self.check(&TokenKind::UpTack) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultRequiresFailable));
        }
        Ok(expr)
    }

    /// Parse an assignment without the trailing-`⊥` rejection, so a conversion assignment tail
    /// can claim the `⊥` default that follows its value.
    pub(super) fn parse_assignment_open(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_copy_into(&mut self, target: Expr, start: Span) -> Result<Expr, ParseError> {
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
    fn parse_or(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_and(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_equality(&mut self) -> Result<Expr, ParseError> {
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
    fn bang_eq_ascii_pair(&self) -> bool {
        self.check(&TokenKind::Bang)
            && self.peek_at(1).kind == TokenKind::Eq
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Whether the cursor holds an adjacent ASCII arrow `<-` or `->`.
    fn ascii_arrow_pair(&self, left: &TokenKind, right: &TokenKind) -> bool {
        self.peek().kind == *left
            && self.peek_at(1).kind == *right
            && self.peek_at(1).span.start == self.peek().span.end
    }

    /// Report an ASCII arrow at its own span and recover as the value it introduced.
    fn ascii_arrow_expression(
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
    fn parse_comparison(&mut self) -> Result<Expr, ParseError> {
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
    fn record_retired_ascii_comparison(&mut self, operator: &str, glyph: &str) {
        let span = self.current_span();
        // A speculative sub-parse that is re-run must not report the same operator twice.
        if self.errors.iter().any(|err| {
            err.span == span && err.diagnostic_id == Some(DiagnosticId::ComparisonAsciiRetired)
        }) {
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
    fn record_retired_sink_into_glyph(&mut self) {
        let span = self.current_span();
        // A speculative sub-parse that is re-run must not report the same glyph twice.
        if self.errors.iter().any(|err| {
            err.span == span && err.diagnostic_id == Some(DiagnosticId::SinkIntoGlyphRetired)
        }) {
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
    fn record_retired_membership_keyword(&mut self) {
        let span = self.current_span();
        let keyword = match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        };
        // A speculative sub-parse that is re-run must not report the same word twice.
        if self.errors.iter().any(|err| {
            err.span == span && err.diagnostic_id == Some(DiagnosticId::MembershipKeywordRetired)
        }) {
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
    fn parse_format(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_bitwise_or(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_bitwise_xor(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_bitwise_and(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_shift(&mut self) -> Result<Expr, ParseError> {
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
    pub(super) fn parse_implied_range_kind(&mut self) -> Option<RangeKind> {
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
    pub(super) fn zero_literal_at(&mut self, span: Span) -> Expr {
        Expr {
            id: self.next_id(),
            kind: ExprKind::Literal(Literal::Int(0)),
            span,
        }
    }

    /// Parse one range bound at the tight (unary) or full additive tier.
    pub(super) fn parse_range_bound_or_unary(&mut self, tight: bool) -> Result<Expr, ParseError> {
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
    fn parse_range(&mut self) -> Result<Expr, ParseError> {
        let left = self.parse_range_bound()?;
        let kind = self.parse_range_kind();
        self.parse_range_tail(left, kind, false, false)
    }

    /// Parse an unbounded zero-start loop head `∞ [per <step>]`.
    ///
    /// GRAMMAR: `unbounded_range := '∞' ('per' additive_expr)?`.
    /// Lowers to the same `Intervallum` shape as `0 ‥ ∞` with `implied_start: true`
    /// so `radix-hir-faber` preserves `for ∞` verbatim.
    pub(super) fn parse_unbounded_range(&mut self, tight: bool) -> Result<Expr, ParseError> {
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
    pub(super) fn is_infinity_bound(expr: &Expr) -> bool {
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
    pub(super) fn parse_range_tail(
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
    fn parse_range_with_conversion(&mut self) -> Result<Expr, ParseError> {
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

    fn at_conversion_postfix(&self) -> bool {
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
    fn peek_binary_operator(&self) -> Option<()> {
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
    fn parse_range_bound(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_additive_inner(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_multiplicative_inner(&mut self) -> Result<Expr, ParseError> {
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
    fn reassociate_gradient_selection(&mut self, expr: Expr) -> Expr {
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
    fn parse_coalesce_inner(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_or_rhs(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_unary_inner(&mut self) -> Result<Expr, ParseError> {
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

    fn check_keyword_id(&self, id: radix_lexer::KeywordId) -> bool {
        self.check_keyword_id_at(0, id)
    }

    fn check_keyword_id_at(&self, offset: usize, id: radix_lexer::KeywordId) -> bool {
        matches!(
            self.peek_at(offset).kind,
            TokenKind::Ident(sym) if self.keyword_claim_key(sym) == Some(id.canonical_key())
        )
    }

    fn current_ident_spelling(&self) -> String {
        match self.peek().kind {
            TokenKind::Ident(sym) => self.interner.resolve(sym).to_owned(),
            _ => String::new(),
        }
    }

    fn same_line_between_offsets(&self, left_offset: usize, right_offset: usize) -> bool {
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

    fn retired_type_test_ident_starts_type(&self, sym: Symbol) -> bool {
        match self.keyword_claim_key(sym).and_then(lookup_keyword_spec) {
            Some(spec) => matches!(
                spec.scope,
                KeywordScope::Contextual(owners)
                    if owners.iter().any(|owner| matches!(
                        owner,
                        KeywordOwner::TypeName | KeywordOwner::Literal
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
    fn retired_type_test_rhs_follows(&self, op_offset: usize, rhs_offset: usize) -> bool {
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

    fn record_retired_type_test_word(&mut self, span: Span, operator: String, glyph: &'static str) {
        if self.errors.iter().any(|err| {
            err.span == span && err.diagnostic_id == Some(DiagnosticId::TypeTestWordRetired)
        }) {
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
    fn retired_prefix_not_operand_follows(&self) -> bool {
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
    fn reject_math_word_tight_minus(&mut self) {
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
        if !self.errors.iter().any(|err| {
            err.span == span && err.diagnostic_id == Some(DiagnosticId::MathWordTightMinus)
        }) {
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
    fn math_prefix_word(&self) -> Option<&'static str> {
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
    fn token_starts_operand_only(kind: &TokenKind) -> bool {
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
    fn ident_starts_prefix_operand(&self, symbol: Symbol) -> bool {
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
    /// GRAMMAR: `implied_range` is admitted only in an `itera_clause`; expression position must
    /// refuse its range-word spelling rather than silently construct a range value.
    /// EDGE: require whitespace and an operand-only token so calls, indexes and binary operators
    /// continue to parse as identifier expressions; keyword-owned statement words are not values.
    fn range_word_starts_implied_range(&self) -> bool {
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
    fn parse_rounding_glyph(&mut self) -> Result<Expr, ParseError> {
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
    pub(super) fn can_start_expression(kind: &TokenKind) -> bool {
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
    fn can_start_prefix_operand(kind: &TokenKind) -> bool {
        Self::can_start_expression(kind) && !matches!(kind, TokenKind::LBrace)
    }

    /// Parse a statement-boundary promise without treating an operator on the
    /// awaited result as part of the promise.
    pub(super) fn parse_await_promise(&mut self) -> Result<Expr, ParseError> {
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
    pub(super) fn nested_await_refusal(&self) -> Option<ParseError> {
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
    fn reject_retired_literal_prefix_predicate(&self) -> Result<(), ParseError> {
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
    pub(super) fn operand_starts_same_line(&self) -> bool {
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
    pub(super) fn peek_at_one_starts_prefix_operand(&self) -> bool {
        match self.peek_at(1).kind {
            TokenKind::Ident(sym) => self.ident_starts_prefix_operand(sym),
            ref kind => Self::can_start_prefix_operand(kind),
        }
    }

    /// Return the canonical diagnostic predicate and replacement, or `None` if unclaimed.
    ///
    /// The keyword claim is reader-aware; these static strings describe the
    /// migration rather than serve as replacement tokens inserted into the source.
    fn literal_prefix_predicate_replacement(&self) -> Option<(&'static str, &'static str)> {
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
    fn looks_like_following_field_member(&self) -> bool {
        self.can_start_type_name(&self.peek_at(1).kind)
            && matches!(self.peek_at(2).kind, TokenKind::Ident(_))
    }

    /// Recognize a primitive/width spelling or an initially uppercase nominal candidate.
    ///
    /// Reader type maps are applied before the built-in test. Capitalization is
    /// only a syntax heuristic; this does not query declarations or resolve a type.
    fn can_start_type_name(&self, kind: &TokenKind) -> bool {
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

    /// Parse postfix operations at the tightest tier, with conversions when enabled.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   postfix := primary suffix*
    ///   suffix := call | member | index | transpose | imaginary | gradient | cast
    ///           | optional-chain | non-null-chain | conversion
    ///   call := [type-args] `(` args `)`
    ///   member := `.` ident
    ///   index := `[` expr `]`
    ///   transpose := `⊺`
    ///   imaginary := `ⅈ`
    ///   gradient := '∇' ['[' expression (',' expression)* ']']
    ///   cast := `∷` type
    ///   optional-chain := '?' ident | '?[' expr `]` | '?(' args `)`
    ///   non-null-chain := '!' ident | '![' expr `]` | '!(' args `)`
    ///   conversion := '↦' target ['via' ident] ['⊥' default]
    /// ```
    ///
    /// Keeping every postfix form in one loop preserves left-to-right chaining
    /// (`a.b(c)[d]`) and prevents casts/conversions from accidentally binding at
    /// a different level than calls or optional chaining. The gradient suffix
    /// consumes its optional selector bracket here, before the loop resumes, so
    /// later postfix operations apply to the gradient result — never to the
    /// selector list. A tentative `<...>` commits as call arguments only when
    /// `(` follows; otherwise the cursor is restored for comparison parsing.
    /// Each possible suffix charges the fold budget before dispatch, even a
    /// failed generic-call probe. A call default is handled after the loop,
    /// only when the chain's final node is an ordinary `Call`.
    fn parse_postfix_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let mut expr = self.parse_primary()?;

        loop {
            if self.budget_exhausted {
                return Err(self.spent_budget_error(ParseErrorKind::ExpressionInvalid, start));
            }
            let has_conversion_postfix =
                self.conversion_postfix_enabled && self.at_conversion_postfix();
            let at_retired_qdot = self.at_retired_dotted_member(&TokenKind::Question);
            let at_opt_member = self.at_optional_member();
            let at_retired_bdot = self.at_retired_dotted_member(&TokenKind::Bang);
            let at_non_null_member = self.at_non_null_member();
            let at_member_dot = self.check(&TokenKind::Dot) && !self.at_ascii_range_dots();
            let has_postfix = self.check(&TokenKind::LtAscii)
                || self.check(&TokenKind::LParen)
                || at_member_dot
                || self.check(&TokenKind::LBracket)
                || self.check(&TokenKind::Transpose)
                || self.check(&TokenKind::Imaginary)
                || matches!(
                    self.peek().kind,
                    TokenKind::RetiredGlyph {
                        canonical: radix_lexer::CanonicalGlyphToken::Transpose,
                        ..
                    }
                )
                || self.check(&TokenKind::Nabla)
                || at_retired_qdot
                || at_opt_member
                || self.check(&TokenKind::QuestionBracket)
                || self.check(&TokenKind::QuestionParen)
                || at_retired_bdot
                || at_non_null_member
                || self.check(&TokenKind::BangBracket)
                || self.check(&TokenKind::BangParen)
                || (self.check(&TokenKind::Bang) && !self.bang_eq_ascii_pair())
                || self.check_keyword(&TokenKind::Verte)
                || has_conversion_postfix;
            if has_postfix {
                self.charge_fold(start)?;
            }
            if self.check(&TokenKind::LtAscii) {
                let checkpoint = self.checkpoint();
                if let Ok(type_args) = self.parse_call_type_args()
                    && self.check(&TokenKind::LParen)
                {
                    self.warn_unindented_postfix();
                    expr = self.parse_call_postfix(start, expr, type_args)?;
                    continue;
                }
                self.restore(checkpoint);
                break;
            } else if self.check(&TokenKind::LParen) {
                self.warn_unindented_postfix();
                expr = self.parse_call_postfix(start, expr, Vec::new())?;
            } else if at_member_dot {
                expr = self.parse_member_postfix(start, expr)?;
            } else if self.check(&TokenKind::LBracket) {
                self.warn_unindented_postfix();
                expr = self.parse_index_postfix(start, expr)?;
            } else if let TokenKind::RetiredGlyph {
                canonical: radix_lexer::CanonicalGlyphToken::Transpose,
                id,
            } = self.peek().kind
            {
                if !self.record_retired_glyph(radix_lexer::CanonicalGlyphToken::Transpose, id) {
                    break;
                }
                expr = self.parse_transpose_postfix(start, expr);
            } else if self.check(&TokenKind::Transpose) {
                expr = self.parse_transpose_postfix(start, expr);
            } else if self.check(&TokenKind::Imaginary) {
                expr = self.parse_imaginary_postfix(start, expr);
            } else if self.check(&TokenKind::Nabla) {
                expr = self.parse_gradient_postfix(start, expr)?;
            } else if at_retired_qdot {
                expr = self.parse_retired_dotted_member(start, expr, PostfixFamily::Optional)?;
            } else if at_opt_member {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Member,
                )?;
            } else if self.check(&TokenKind::QuestionBracket) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Index,
                )?;
            } else if self.check(&TokenKind::QuestionParen) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::Optional,
                    PostfixPayload::Call,
                )?;
            } else if at_retired_bdot {
                expr = self.parse_retired_dotted_member(start, expr, PostfixFamily::NonNull)?;
            } else if at_non_null_member {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Member,
                )?;
            } else if self.check(&TokenKind::BangBracket) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Index,
                )?;
            } else if self.check(&TokenKind::BangParen) {
                expr = self.parse_postfix_payload(
                    start,
                    expr,
                    PostfixFamily::NonNull,
                    PostfixPayload::Call,
                )?;
            } else if self.check(&TokenKind::Bang) && !self.bang_eq_ascii_pair() {
                let bang_span = self.current_span();
                self.advance();
                self.errors.push(ParseError::from_id(
                    DiagnosticId::PostfixBangUnwrapRejected,
                    ParseErrorKind::ExpressionInvalid,
                    bang_span,
                ));
            } else if self.check_keyword(&TokenKind::Verte) {
                expr = self.parse_ascription_postfix(start, expr)?;
            } else if has_conversion_postfix {
                expr = self.parse_conversion_postfix(expr, start)?;
            } else {
                break;
            }
        }

        if matches!(expr.kind, ExprKind::Call(_) | ExprKind::Route(_))
            && self.check(&TokenKind::UpTack)
        {
            return self.parse_call_default(start, expr);
        }
        Ok(expr)
    }

    pub(super) fn warn_unindented_postfix(&mut self) {
        let Some(statement) = self.statement_start else {
            return;
        };
        let span = self.current_span();
        let Some(before) = self.source.get(..span.start as usize) else {
            return;
        };
        let Some(stmt_before) = self.source.get(..statement.start as usize) else {
            return;
        };
        // A postfix crosses a physical line relative to the preceding token, not
        // merely relative to the statement (which may itself be multiline).
        let previous = self.previous_span();
        let Some(gap) = self.source.get(previous.end as usize..span.start as usize) else {
            return;
        };
        if !gap.contains('\n') {
            return;
        }
        let column = before.rsplit('\n').next().unwrap_or("").chars().count();
        let statement_column = stmt_before
            .rsplit('\n')
            .next()
            .unwrap_or("")
            .chars()
            .count();
        if column <= statement_column {
            let delimiter = if self.check(&TokenKind::LParen) {
                "("
            } else {
                "["
            };
            self.syntax_deprecations.push(
                ParseError::from_id(
                    DiagnosticId::UnindentedPostfixContinuation,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                )
                .with_arg("delimiter", delimiter),
            );
        }
    }

    /// Parse the `⊥ default` that follows a chain whose final node is a call.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   callDefault := call '⊥' unary
    /// ```
    ///
    /// WHY: the default binds at the postfix tier, like the conversion
    /// default, so `f() ⊥ 0 + 1` is `(f() ⊥ 0) + 1`. Only a call operand is
    /// admitted here; whether the call is failable is a semantic question.
    fn parse_call_default(&mut self, start: Span, call: Expr) -> Result<Expr, ParseError> {
        self.advance();
        let default = Box::new(self.parse_unary_inner()?);
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultWithPropagation));
        }
        Ok(self.postfix_expr(
            start,
            ExprKind::CallDefault(CallDefaultExpr {
                call: Box::new(call),
                default,
            }),
        ))
    }

    /// Allocate a postfix wrapper spanning `start` through the last consumed token.
    ///
    /// The caller has already consumed and validated its suffix, including any
    /// closing delimiter; this helper neither parses nor charges a fold.
    fn postfix_expr(&mut self, start: Span, kind: ExprKind) -> Expr {
        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Expr { id, kind, span }
    }

    /// Finish a call with the cursor on `(` and already-parsed type arguments.
    ///
    /// An empty `type_args` means no explicit list was supplied. Only a direct
    /// string or forma literal callee permits argument labels; parentheses or
    /// other expression wrappers do not qualify. Consumes both parentheses and
    /// propagates argument or missing-close errors without rolling back.
    fn parse_call_postfix(
        &mut self,
        start: Span,
        callee: Expr,
        type_args: Vec<GenericArgExpr>,
    ) -> Result<Expr, ParseError> {
        self.advance();
        let allows_template_labels = matches!(
            &callee.kind,
            ExprKind::Literal(Literal::String(_) | Literal::Template(_))
        );
        let args = self.parse_argument_list(allows_template_labels)?;
        self.expect_issue(&TokenKind::RParen, DiagnosticId::CallArgumentsEnd)?;
        // A policy modifier on a call belongs inside `<...>` (`call<via sum>(...)`),
        // never as a trailing `via <ident>` clause. Preserve trailing `via` when this
        // call sits directly at the top level of a conversion RHS (`↤` / `↦`).
        if self.conversion_rhs_allows_via_at != Some(self.expression_contexts)
            && !self.raw_newline_before_next_word()
            && self.check_keyword_ident(TokenKind::Via)
        {
            let checkpoint = self.checkpoint();
            let via_span = self.current_span();
            self.advance();
            if !self.raw_newline_before_next_word()
                && matches!(self.peek().kind, TokenKind::Ident(_))
            {
                return Err(ParseError::from_id(
                    DiagnosticId::CallTrailingViaPolicy,
                    ParseErrorKind::ExpressionInvalid,
                    via_span,
                ));
            }
            self.restore(checkpoint);
        }
        Ok(self.postfix_expr(
            start,
            ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args,
                args,
            }),
        ))
    }

    /// Consume `.` and one contextual member identifier, preserving the receiver chain.
    fn parse_member_postfix(&mut self, start: Span, object: Expr) -> Result<Expr, ParseError> {
        self.advance();
        let member = self.parse_member_ident()?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member,
            }),
        ))
    }

    /// Consume `[` and one full index expression, requiring the matching `]`.
    ///
    /// A comma after that expression is rejected with the coordinate-index hint;
    /// rank and index-type validity are not known until semantic analysis.
    fn parse_index_postfix(&mut self, start: Span, object: Expr) -> Result<Expr, ParseError> {
        self.advance();
        let index = Box::new(self.parse_expression()?);
        // `m[r, c]` is a coordinate read spelled as one bracketed list,
        // `m[[r, c]]`. The comma after the first index is the did-you-mean
        // hinge; the receiver's rank is unknown at parse time, so the hint
        // applies to every rank-N coordinate index.
        if self.check(&TokenKind::Comma) {
            return Err(ParseError::from_id(
                DiagnosticId::IndexCoordinateComma,
                ParseErrorKind::Expected,
                self.current_span(),
            ));
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::IndexEnd)?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Index(IndexExpr {
                object: Box::new(object),
                index,
            }),
        ))
    }

    /// Record the migration diagnostic while preserving the transpose marker for recovery.
    /// Consume `⊺` and wrap `object` in a zero-argument call of the marker method.
    ///
    /// The marker member span is the glyph; member and call spans cover the
    /// complete receiver chain. Typechecking, not parsing, enforces the glyph's
    /// operand/rank restrictions before selecting the transpose intrinsic.
    fn parse_transpose_postfix(&mut self, start: Span, object: Expr) -> Expr {
        let glyph_span = self.current_span();
        self.advance();
        // The private marker and canonical intrinsic spellings are already in
        // the source interner (interned once at parser construction) so
        // semantic checking can rewrite the HIR method name without inventing
        // a second string table.
        let method = Ident {
            name: self.transpose_marker_glyph_method,
            span: glyph_span,
        };
        let callee = Expr {
            id: self.next_id(),
            kind: ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member: method,
            }),
            span: start.merge(glyph_span),
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args: Vec::new(),
            }),
            span: start.merge(glyph_span),
        }
    }

    /// Consume `ⅈ` and wrap `object` in a zero-argument call of the imaginary marker method.
    ///
    /// GRAMMAR: `imaginary_suffix := 'ⅈ'` in `call_expr`.
    /// The marker member span is the glyph; member and call spans cover the complete
    /// receiver chain. Typechecking, not parsing, enforces signed binary float or
    /// complex operand restrictions.
    fn parse_imaginary_postfix(&mut self, start: Span, object: Expr) -> Expr {
        let glyph_span = self.current_span();
        self.advance();
        let method = Ident {
            name: self.imaginary_marker_glyph_method,
            span: glyph_span,
        };
        let callee = Expr {
            id: self.next_id(),
            kind: ExprKind::Member(MemberExpr {
                size_projection: None,
                object: Box::new(object),
                member: method,
            }),
            span: start.merge(glyph_span),
        };
        Expr {
            id: self.next_id(),
            kind: ExprKind::Call(CallExpr {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args: Vec::new(),
            }),
            span: start.merge(glyph_span),
        }
    }

    /// Parse the postfix gradient suffix `∇ [places]?` bound to an already-parsed
    /// forward expression.
    ///
    /// The gradient glyph is a structural postfix operator, never a prefix unary
    /// form. The optional selector bracket is consumed here, before the ordinary
    /// postfix loop resumes, so later postfix operations apply to the gradient
    /// result. Trivia is ignored, so `loss(x) ∇[x]` and `loss(x) ∇ [x]` have
    /// the same syntax shape. An empty selector vector means no bracket was
    /// authored; explicit `∇ []` is an error. Selector expressions are kept in
    /// source order, and semantic analysis determines whether they are places.
    fn parse_gradient_postfix(&mut self, start: Span, call: Expr) -> Result<Expr, ParseError> {
        self.advance();
        let selectors = if self.check(&TokenKind::LBracket) {
            self.advance();
            if self.check(&TokenKind::RBracket) {
                return Err(self.expected_expression_error(DiagnosticId::GradientEmptySelectorList));
            }
            let mut selectors = Vec::new();
            loop {
                selectors.push(self.parse_expression()?);
                if !self.consume_item_separator(&TokenKind::RBracket, "gradient_selectors")? {
                    break;
                }
            }
            self.expect_issue(&TokenKind::RBracket, DiagnosticId::GradientSelectorsEnd)?;
            selectors
        } else {
            Vec::new()
        };
        Ok(self.postfix_expr(
            start,
            ExprKind::Gradient(GradientExpr {
                call: Box::new(call),
                selectors,
            }),
        ))
    }

    /// Whether the token at `offset` can occupy a member-identifier slot.
    fn peek_is_member_ident_at(&self, offset: usize) -> bool {
        let kind = &self.peek_at(offset).kind;
        matches!(kind, TokenKind::Ident(_))
            || radix_lexer::keyword_allowed_as_ident(KeywordOwner::MemberIdentifier, kind).is_some()
    }

    /// Whether the cursor sits on a retired dotted member opener (`?.` or `!.`).
    fn at_retired_dotted_member(&self, kind: &TokenKind) -> bool {
        self.check(kind)
            && !self.raw_newline_after_current_word()
            && matches!(self.peek_at(1).kind, TokenKind::Dot)
    }

    /// Whether the cursor sits on an optional member access (`?field`).
    ///
    /// EDGE: leaves retired `? :` ternaries (including complex then-branches)
    /// to the conditional tier via `retired_question_colon_ahead` so it reports
    /// `E0383` instead of claiming an optional member and stranding the colon.
    fn at_optional_member(&self) -> bool {
        self.check(&TokenKind::Question)
            && !self.raw_newline_after_current_word()
            && self.peek_is_member_ident_at(1)
            && !self.retired_question_colon_ahead()
    }

    /// Whether the cursor sits on a non-null member access (`!field`).
    ///
    /// EDGE: leaves bare `x!` before a terminator or newline to `PostfixBangUnwrapRejected`.
    fn at_non_null_member(&self) -> bool {
        self.check(&TokenKind::Bang)
            && !self.bang_eq_ascii_pair()
            && !self.raw_newline_after_current_word()
            && self.peek_is_member_ident_at(1)
    }

    /// Reject retired `?.` / `!.` with `E1888` and recover as a dotless member chain.
    fn parse_retired_dotted_member(
        &mut self,
        start: Span,
        object: Expr,
        family: PostfixFamily,
    ) -> Result<Expr, ParseError> {
        let op_start = self.current_span();
        self.advance();
        let dot_span = self.current_span();
        self.advance();
        let (operator, replacement) = match family {
            PostfixFamily::Optional => ("?.", "?"),
            PostfixFamily::NonNull => ("!.", "!"),
        };
        self.errors.push(
            ParseError::from_id(
                DiagnosticId::DottedAccessOperatorRetired,
                ParseErrorKind::ExpressionInvalid,
                op_start.merge(dot_span),
            )
            .with_arg("operator", operator)
            .with_arg("replacement", replacement),
        );
        let member = self.parse_member_ident()?;
        let kind = match family {
            PostfixFamily::Optional => ExprKind::OptionalChain(OptionalChainExpr {
                object: Box::new(object),
                chain: OptionalChainKind::Member(member),
            }),
            PostfixFamily::NonNull => ExprKind::NonNull(NonNullExpr {
                object: Box::new(object),
                chain: NonNullKind::Member(member),
            }),
        };
        Ok(self.postfix_expr(start, kind))
    }

    /// Parse the payload after a recognized optional or non-null postfix opener.
    ///
    /// The cursor is on `?`, `!`, or a combined token such as `?[` or `!(`; `family` and
    /// `payload` must match it because this helper advances without rechecking.
    /// Member names use contextual member grammar; index and call payloads own
    /// their closing delimiter. Both call families disallow template labels.
    /// The syntax family is preserved for later nullability/argument checking.
    fn parse_postfix_payload(
        &mut self,
        start: Span,
        object: Expr,
        family: PostfixFamily,
        payload: PostfixPayload,
    ) -> Result<Expr, ParseError> {
        self.advance();
        match family {
            PostfixFamily::Optional => {
                let chain = match payload {
                    PostfixPayload::Member => OptionalChainKind::Member(self.parse_member_ident()?),
                    PostfixPayload::Index => {
                        let index = Box::new(self.parse_expression()?);
                        self.expect_issue(&TokenKind::RBracket, DiagnosticId::OptionalIndexEnd)?;
                        OptionalChainKind::Index(index)
                    }
                    PostfixPayload::Call => {
                        let args = self.parse_argument_list(false)?;
                        self.expect_issue(
                            &TokenKind::RParen,
                            DiagnosticId::OptionalCallArgumentsEnd,
                        )?;
                        OptionalChainKind::Call(args)
                    }
                };
                Ok(self.postfix_expr(
                    start,
                    ExprKind::OptionalChain(OptionalChainExpr {
                        object: Box::new(object),
                        chain,
                    }),
                ))
            }
            PostfixFamily::NonNull => {
                let chain = match payload {
                    PostfixPayload::Member => NonNullKind::Member(self.parse_member_ident()?),
                    PostfixPayload::Index => {
                        let index = Box::new(self.parse_expression()?);
                        self.expect_issue(&TokenKind::RBracket, DiagnosticId::NotNullIndexEnd)?;
                        NonNullKind::Index(index)
                    }
                    PostfixPayload::Call => {
                        let args = self.parse_argument_list(false)?;
                        self.expect_issue(
                            &TokenKind::RParen,
                            DiagnosticId::NotNullCallArgumentsEnd,
                        )?;
                        NonNullKind::Call(args)
                    }
                };
                Ok(self.postfix_expr(
                    start,
                    ExprKind::NonNull(NonNullExpr {
                        object: Box::new(object),
                        chain,
                    }),
                ))
            }
        }
    }

    /// Consume the type-ascription suffix and wrap the operand with a full type.
    ///
    /// The cursor is on `∷`. This records `Verte` without proving that the operand
    /// has the stated type; checking and constructor interpretation happen later.
    fn parse_ascription_postfix(&mut self, start: Span, expr: Expr) -> Result<Expr, ParseError> {
        self.advance();
        let ty = self.parse_type()?;
        Ok(self.postfix_expr(
            start,
            ExprKind::Ascribe(AscribeExpr {
                expr: Box::new(expr),
                ty,
            }),
        ))
    }

    /// Attach `↦` or `↠` with a type target, optional hint and unary-tight default.
    fn parse_conversion_postfix(
        &mut self,
        operand: Expr,
        span_start: Span,
    ) -> Result<Expr, ParseError> {
        if self.check(&TokenKind::ConversioShaped) {
            let operator_span = self.peek().span;
            self.shaped_operator_spans.push(operator_span);
            self.advance();
            let (target, via, recovery, span) = self.parse_conversion_type_tail(span_start)?;
            return Ok(Expr {
                id: self.next_id(),
                kind: ExprKind::ShapedConversion(ShapedConversionExpr {
                    operator_span,
                    expr: Box::new(operand),
                    target,
                    via,
                    recovery,
                }),
                span,
            });
        }
        self.advance();
        let tail = self.parse_conversion_tail(span_start)?;
        let span = tail.span;
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Conversion(ConversionExpr {
                expr: Box::new(operand),
                target: tail.target,
                via: tail.via,
                recovery: tail.recovery,
            }),
            span,
        })
    }

    /// Parse a conversion tail once the `↦` has been advanced past: the target,
    /// the retired-hint check, the optional `via` hint, the `⇥` and `vel`
    /// refusals, and the optional `⊥` default. Shared by the postfix expression
    /// form and the `itera` head-binder tail; `span_start` is what the tail's
    /// span extends from (the operand for the expression form, the `↦` itself
    /// for a head binder).
    pub(super) fn parse_conversion_tail(
        &mut self,
        span_start: Span,
    ) -> Result<ConversionTail, ParseError> {
        let (target, via, recovery, span) = self.parse_conversion_type_tail(span_start)?;
        Ok(ConversionTail {
            target: ConversionTarget::Explicit(target),
            via,
            recovery,
            span,
        })
    }

    /// Parse the shared scalar and shaped conversion type tail.
    fn parse_conversion_type_tail(
        &mut self,
        span_start: Span,
    ) -> Result<(TypeExpr, Option<PolicyClause>, Option<Box<Expr>>, Span), ParseError> {
        let previous_allows_via = self.conversion_rhs_allows_via_at;
        self.conversion_rhs_allows_via_at = Some(self.expression_contexts);
        let target_result = self.parse_conversion_target_type();
        self.conversion_rhs_allows_via_at = previous_allows_via;
        let target_ty = target_result?;
        self.reject_retired_conversion_hint(&target_ty)?;
        let via = self.parse_policy_clause()?;
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let recovery = self.parse_inline_default()?;
        if self.check_keyword_ident(TokenKind::Vel) || self.check(&TokenKind::Coalesce) {
            return Err(self.invalid_expression_error(DiagnosticId::ConversionRecoveryUsesCoalesce));
        }
        let span = span_start.merge(self.previous_span());
        Ok((target_ty, via, recovery, span))
    }

    /// Reject retired hint spellings on an explicit `↦` target.
    ///
    /// A conversion hint belongs in a `via` clause, not a type argument. Two
    /// retired spellings get a specific diagnostic pointing at the
    /// clause: the hint as a further type argument of the scalar head
    /// (`ascii<N, hex>`, `littera<code>`) and the hint as a bracketed tail
    /// after the target (`list<b8, magnitudo 16><le>`). The wrapped numeric spelling
    /// (`int<u32, Bits>`) is rejected earlier, in type position, as a whole.
    ///
    /// WHY: only the scalar heads that ever took a hint are checked, so a
    /// user type named `Code` or `Bits` stays a legal type argument
    /// (`↦ list<Code>`).
    fn reject_retired_conversion_hint(&mut self, ty: &TypeExpr) -> Result<(), ParseError> {
        if let Some(span) = self.retired_type_argument_hint(ty) {
            return Err(ParseError::from_id(
                DiagnosticId::ConversionHintTypeArgument,
                ParseErrorKind::ExpressionInvalid,
                span,
            ));
        }
        if self.check(&TokenKind::LtAscii) {
            let span = self.current_span();
            let checkpoint = self.checkpoint();
            self.advance();
            let is_hint_tail = matches!(
                self.peek().kind,
                TokenKind::Ident(sym)
                    if radix_types::numeric_width::is_conversio_radix_hint(
                        self.interner.resolve(sym)
                    )
            ) && matches!(self.peek_at(1).kind, TokenKind::GtAscii);
            if is_hint_tail {
                return Err(ParseError::from_id(
                    DiagnosticId::ConversionHintTailArgument,
                    ParseErrorKind::ExpressionInvalid,
                    span,
                ));
            }
            self.restore(checkpoint);
        }
        Ok(())
    }

    /// Find the first retired hint argument of a supported scalar target head.
    ///
    /// `None` means no recognized hint at the checked slots, including a target
    /// other than a named `ascii` or `littera`. This is not general type validation.
    fn retired_type_argument_hint(&self, ty: &TypeExpr) -> Option<Span> {
        let TypeExprKind::Named(head, args) = &ty.kind else {
            return None;
        };
        // Slot 1 of `ascii` is the capacity; `littera` has no other argument,
        // so its slot 0 is the hint. The numeric heads never carry arguments
        // here: the wrapped numeric spelling is rejected in type position.
        let first_hint_slot = match ty.builtin_head {
            Some(radix_syntax::SyntaxBuiltinTypeHead::Ascii) => 1,
            Some(radix_syntax::SyntaxBuiltinTypeHead::Char) => 0,
            Some(_) => return None,
            None => match radix_types::Primitive::from_name(self.interner.resolve(head.name))? {
                radix_types::Primitive::Ascii => 1,
                radix_types::Primitive::Char => 0,
                _ => return None,
            },
        };
        args.iter().skip(first_hint_slot).find_map(|arg| {
            let ident = match arg {
                GenericArgExpr::Name(ident) => ident,
                GenericArgExpr::Type(TypeExpr {
                    kind: TypeExprKind::Named(ident, inner),
                    ..
                }) if inner.is_empty() => ident,
                _ => return None,
            };
            radix_types::numeric_width::is_conversio_radix_hint(self.interner.resolve(ident.name))
                .then_some(ident.span)
        })
    }

    /// Parse the optional `via HINT` clause after a conversion target or value.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   `via_clause` := 'via' IDENTIFIER
    /// ```
    ///
    /// WHY: `via` is contextual (never reserved): real programs bind it as an
    /// ordinary name. It is claimed only on the same line as the conversion
    /// target, so a following statement that starts with the identifier `via`
    /// stays a new statement. The clause binds tighter than the `⊥` default:
    /// `x ↦ u32 via hex ⊥ 0` is `(x ↦ u32 via hex) ⊥ 0`. Whether the hint is
    /// known, and whether the target takes one, is semantic (lowering). `None`
    /// leaves the cursor unchanged; an authored `via` must have an identifier
    /// hint on that same line or it returns `conversio_via_missing_hint`.
    pub(super) fn parse_policy_clause(&mut self) -> Result<Option<PolicyClause>, ParseError> {
        if !self.check_keyword_ident(TokenKind::Via) || self.raw_newline_before_next_word() {
            return Ok(None);
        }
        let via_span = self.current_span();
        self.advance();
        if !self.raw_newline_before_next_word()
            && let TokenKind::Ident(name) = self.peek().kind
        {
            let span = self.current_span();
            self.advance_non_keyword();
            let policy = self
                .keyword_claim_id(name)
                .and_then(ConversionPolicy::from_keyword_id);
            if policy.is_some() {
                self.record_deprecated_keyword_symbol(name, span);
            }
            return Ok(Some(PolicyClause {
                word: Ident { name, span },
                policy,
            }));
        }
        Err(ParseError::from_id(
            DiagnosticId::ConversionViaMissingHint,
            ParseErrorKind::ExpressionInvalid,
            via_span,
        ))
    }

    /// Parse an optional `⊥ default` into the `recovery` slot.
    ///
    /// Absence returns `None` without consumption. A present default is unary-tight;
    /// parentheses can widen it to a full expression.
    ///
    /// One expression either propagates or defaults, never both: a `⇥` after
    /// the default is rejected with `default_with_propagation`.
    pub(super) fn parse_inline_default(&mut self) -> Result<Option<Box<Expr>>, ParseError> {
        if !self.eat(&TokenKind::UpTack) {
            return Ok(None);
        }
        let default = self.parse_unary_inner()?;
        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultWithPropagation));
        }
        Ok(Some(Box::new(default)))
    }

    /// Recognize canonical built-in and width-sugar names that select a type target.
    ///
    /// Callers map reader surfaces first. This fixed syntactic set is not a name
    /// resolver: user-defined types are handled by capitalization/path heuristics.
    fn is_conversion_type_keyword(name: &str) -> bool {
        if radix_types::numeric_width::is_numeric_width_type_sugar(name)
            || radix_types::numeric_width::complex_sugar_width_marker(name).is_some()
            || radix_types::numeric_width::vector_sugar_width_marker(name).is_some()
        {
            return true;
        }

        matches!(
            radix_types::BuiltinTypeHead::from_canonical_name(name),
            Some(
                radix_types::BuiltinTypeHead::Primitive(_)
                    | radix_types::BuiltinTypeHead::Collection(_)
                    | radix_types::BuiltinTypeHead::TensorFamily(
                        radix_types::TensorFamilyKind::Tensor
                            | radix_types::TensorFamilyKind::Vector
                            | radix_types::TensorFamilyKind::Matrix
                            | radix_types::TensorFamilyKind::Range
                            | radix_types::TensorFamilyKind::Sparse
                    )
                    | radix_types::BuiltinTypeHead::IntPolicy(
                        radix_types::IntPolicy::Saturating | radix_types::IntPolicy::Trapping
                    )
                    | radix_types::BuiltinTypeHead::Series
                    | radix_types::BuiltinTypeHead::Record
                    | radix_types::BuiltinTypeHead::Words
                    | radix_types::BuiltinTypeHead::Pages
                    | radix_types::BuiltinTypeHead::Complex
                    | radix_types::BuiltinTypeHead::Signed
                    | radix_types::BuiltinTypeHead::Unsigned
                    | radix_types::BuiltinTypeHead::Decimal
            )
        )
    }

    /// Use the first Unicode scalar's uppercase property as a nominal-type heuristic.
    ///
    /// Empty names return `false`; no declaration lookup is performed.
    fn is_capitalized_type_name(name: &str) -> bool {
        name.chars().next().is_some_and(char::is_uppercase)
    }

    // PRIMARY EXPRESSIONS

    /// Recognize a reader-mapped numeric/vector width head immediately followed by `[`.
    ///
    /// This only selects type parsing; the bracket contents, expression-context
    /// restriction, and required empty construction braces are checked by its caller.
    fn extent_constructor_head(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if self.peek_at(1).kind != TokenKind::LBracket {
            return false;
        }
        let name = self.interner.resolve(sym);
        let latin = self
            .reader_type_latin_keys
            .get(name)
            .map_or(name, String::as_str);
        // Raw-bits list sugar and complex width sugar have no extent constructor:
        // `lb8[0]` and `cf32[0]` remain ordinary indexing, never extent constructors.
        if radix_types::numeric_width::lista_sugar_width_marker(latin)
            .is_some_and(|marker| radix_types::BitsWidth::from_marker(marker).is_some())
            || radix_types::numeric_width::complex_sugar_width_marker(latin).is_some()
        {
            return false;
        }
        radix_types::numeric_width::is_numeric_width_type_sugar(latin)
            || radix_types::numeric_width::vector_sugar_width_marker(latin).is_some()
    }

    /// Long-form built-in type word followed by `<`: `tensor<..>`,
    /// `vector<..>`, `matrix<..>`, and `list<..>` (claimed only to refuse
    /// `list<T, size N> {}` by name). Only a claim candidate; the caller parses
    /// the type speculatively and keeps `<` as the ASCII comparison when the
    /// type does not parse (`vector < n`).
    fn long_form_constructor_head(&self) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        if self.peek_at(1).kind != TokenKind::LtAscii {
            return false;
        }
        let name = self.interner.resolve(sym);
        let latin = self
            .reader_type_latin_keys
            .get(name)
            .map_or(name, String::as_str);
        matches!(
            radix_types::BuiltinTypeHead::from_canonical_name(latin),
            Some(
                radix_types::BuiltinTypeHead::TensorFamily(
                    radix_types::TensorFamilyKind::Tensor
                        | radix_types::TensorFamilyKind::Vector
                        | radix_types::TensorFamilyKind::Matrix
                ) | radix_types::BuiltinTypeHead::Collection(
                    radix_types::CollectionKind::List | radix_types::CollectionKind::Heap
                )
            )
        )
    }

    /// Try a long-form constructor type after the caller has recognized its head.
    ///
    /// A complete tensor/vector/matrix type commits without checking the following
    /// token; the caller then requires empty braces. Other parsed types commit
    /// only before `[` or `{}`. Any attempt that appended diagnostics is rejected.
    /// `None` restores token position, node allocation, and recorded diagnostics;
    /// resource-budget state and interning survive the discarded attempt.
    fn try_parse_long_form_constructor_type(&mut self) -> Option<TypeExpr> {
        let checkpoint = self.checkpoint();
        let error_count = self.errors.len();
        match self.parse_type() {
            Ok(ty) if self.errors.len() == error_count && Self::is_extent_type(&ty) => Some(ty),
            // A collection word is claimed as `list<..> {}` or as the stated
            // bracket constructor `list<..> [ … ]`; anything else keeps `<`
            // as the ASCII comparison.
            Ok(ty)
                if self.errors.len() == error_count
                    && (self.check(&TokenKind::LBracket)
                        || (self.check(&TokenKind::LBrace)
                            && self.peek_at(1).kind == TokenKind::RBrace)) =>
            {
                Some(ty)
            }
            _ => {
                self.errors.truncate(error_count);
                self.restore(checkpoint);
                None
            }
        }
    }

    /// Identify tensor, vector, or matrix syntax eligible for typed-zero construction.
    fn is_extent_type(ty: &TypeExpr) -> bool {
        matches!(
            ty.kind,
            TypeExprKind::Tensor(..) | TypeExprKind::Vector(..) | TypeExprKind::Matrix(..)
        )
    }

    /// Return whether the current token claims a registry keyword identity.
    pub(super) fn is_keyword_key(&self, id: radix_lexer::KeywordId) -> bool {
        self.is_keyword_key_at(0, id)
    }

    /// Return whether the token at `offset` claims a registry keyword identity.
    pub(super) fn is_keyword_key_at(&self, offset: usize, id: radix_lexer::KeywordId) -> bool {
        matches!(self.peek_at(offset).kind, TokenKind::Ident(sym) if self.keyword_claim_id(sym) == Some(id))
    }

    /// Parse `reducta ex … fer init ut carry …` without lowering its carried state.
    fn parse_carried_reduce_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        let LoopClauses {
            clauses,
            apud,
            de_mode,
        } = self.parse_loop_clauses()?;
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
                apud,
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
    fn parse_reduce_expr(&mut self) -> Result<Expr, ParseError> {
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
    /// glyph head `Σ` / `Π` / `∀` / `∃`).
    fn parse_reduce_after_op(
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
            self.parse_coordinate_clause()?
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
            lockstep_bindings,
            binding_conversion,
            lockstep_binding_conversions,
            filters,
            body,
        ) = if has_body {
            let mutability = self.parse_binder_mutability()?;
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
                binders,
                binding_conversion,
                conversions,
                filters,
                body,
            )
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
    fn parse_map_source(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::ExpressionInvalid, start, |parser| {
            parser.with_block_brace_barred(Self::parse_equality)
        })
    }

    /// Parse the staged field map clauses in source order.
    fn parse_map_expr(&mut self) -> Result<Expr, ParseError> {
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
            Some(self.parse_coordinate_clause()?)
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

    fn map_comma_error(&self) -> ParseError {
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
    fn parse_scan_expr(&mut self) -> Result<Expr, ParseError> {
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
    fn scan_operator_error(&self) -> ParseError {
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
    fn scan_total_error(&self) -> ParseError {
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
    fn current_is_scan_total(&self, key: radix_lexer::KeywordId) -> bool {
        let TokenKind::Ident(sym) = self.peek().kind else {
            return false;
        };
        self.keyword_claim_id(sym) == Some(key)
            || self.interner.resolve(sym) == self.keyword_surface(key).as_str()
    }

    /// Report the ascending/descending choices for an explicit scan-order clause.
    fn scan_order_error(&self) -> ParseError {
        self.scan_expected_keyword_error(&[
            radix_lexer::KeywordId::Ascendens,
            radix_lexer::KeywordId::Descendens,
        ])
    }

    /// Build a current-span `Expected` error listing reader-specific keyword choices.
    ///
    /// `keys` contains typed canonical keyword identities, not authored spellings. Alternatives
    /// are joined with the reader's logical-OR word for the shared diagnostic row.
    fn scan_expected_keyword_error(&self, keys: &[radix_lexer::KeywordId]) -> ParseError {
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
    fn parse_sort_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        self.advance();
        if !self.eat_keyword_ident(TokenKind::Via) {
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

    /// Malformed sort expression: a named `PARSE001` issue listing the words
    /// the active locale pack accepts in the failing slot.
    fn sort_error(&self, id: DiagnosticId, list: &'static str) -> ParseError {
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
    fn reduce_operator_error(&self, id: DiagnosticId) -> ParseError {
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
    fn inline_body_head(&self) -> bool {
        self.binder_head_word_at(0)
            && matches!(self.peek_at(1).kind, TokenKind::Ident(_))
            && self.peek_at(2).kind == TokenKind::LBrace
    }

    /// Parse a reduction body: either a braced block or compact `∴ expr` (`{ return expr }`).
    pub(super) fn parse_reduce_body(&mut self) -> Result<BlockStmt, ParseError> {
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
    fn inline_lockstep_body_head(&self) -> bool {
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
    fn parse_reduce_source(&mut self, requires_ex: bool) -> Result<Expr, ParseError> {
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
    fn reduce_named_error(&self, id: DiagnosticId) -> ParseError {
        self.reduce_named_error_at(id, self.current_span())
    }

    /// Build a named `PARSE001` reduction refusal at a caller-selected span.
    fn reduce_named_error_at(&self, id: DiagnosticId, span: Span) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, span)
    }

    /// Return the head word when a former reduction occurs in its old expression shape.
    ///
    /// The words remain ordinary identifiers everywhere else. Only the old
    /// head-plus-source-keyword pair is claimed, so the diagnostic can point
    /// directly to the migration site without reserving the operator word.
    fn retired_reduction_expr_head(&self) -> Option<Symbol> {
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
    fn parse_retired_reduction_expr(&mut self, sym: Symbol) -> Result<Expr, ParseError> {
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
    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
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
                Some(TokenKind::Via | TokenKind::Ex)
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
    fn is_record_constructor_surface(&self, sym: Symbol) -> bool {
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
    fn record_constructor_head(&self) -> bool {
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
    fn parse_record_constructor(&mut self, name: Ident) -> Result<ExprKind, ParseError> {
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
    fn try_parse_qualified_typed_constructor(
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
    fn try_parse_complex_call_constructor(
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
    fn complex_call_type_args(&self, args: &[GenericArgExpr]) -> String {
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

    fn complex_call_shape(&self, shape: &ShapeExpr) -> String {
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
    fn finish_complex_call_args(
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
        if !self.errors.iter().any(|err| {
            err.span == args_span
                && err.diagnostic_id == Some(DiagnosticId::ComplexCallConstructorRetired)
        }) {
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
    fn retired_null_value_error(&self) -> ParseError {
        ParseError::from_id(
            DiagnosticId::RetiredNullValueSpelling,
            ParseErrorKind::ExpressionInvalid,
            self.peek().span,
        )
        .with_arg("replacement", self.null_value_surface())
    }

    /// Build the retired-NaN value spelling error (`E1819`).
    #[inline(never)]
    pub(super) fn retired_nan_value_error(&self, spelling: String) -> ParseError {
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
    fn is_retired_null_value_spelling(&self) -> bool {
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
    fn parse_primary_ident(&mut self) -> Result<Ident, ParseError> {
        self.parse_ident()
    }

    /// Parse `finge` with a nonempty variant path, optional fields, and optional ascription.
    ///
    /// The keyword has not yet been consumed. Omitted or empty field braces both
    /// produce an empty field vector; omitted `∷` leaves `cast: None`. Fields use
    /// `=`, and the cast goes through full type grammar, including qualified paths.
    /// Variant existence, field completeness, and duplicate fields are not checked here.
    fn parse_variant_expr(&mut self) -> Result<Expr, ParseError> {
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
    fn parse_tuple_expr(&mut self) -> Result<Expr, ParseError> {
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
    fn at_open_route_expr(&self) -> bool {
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
    pub(super) fn at_retired_route_block_stmt(&self) -> bool {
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

    fn parse_route_expr(&mut self, is_open: bool) -> Result<Expr, ParseError> {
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

    /// Parse normal-result `→` and alternate-exit `⇥` annotations, in that order.
    ///
    /// Each `None` means that arrow/type pair was absent, not an inferred type
    /// already computed. A present arrow requires a type and propagates its errors.
    /// This helper neither requires nor consumes the following closure-body marker.
    fn parse_optional_closure_signature(
        &mut self,
    ) -> Result<(Option<TypeExpr>, Option<TypeExpr>), ParseError> {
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
        Ok((ret, err))
    }

    // SPECIAL EXPRESSION FORMS

    /// Parse a function-call argument list after `(` has been consumed.
    ///
    /// The cursor is the first argument or `)`. An empty vector means no
    /// arguments were read; EOF also ends the loop, so the caller must require
    /// `)`. This helper leaves that delimiter unconsumed and preserves order.
    /// `allows_template_labels` must be true only for a direct string or forma
    /// literal callee; optional/non-null calls pass false.
    ///
    /// A label precedes an optional axis/access marker, then optional `sparge`,
    /// then the full value expression. Axis and access markers are mutually
    /// exclusive in the produced `Argument`; absent labels/modes are `None`.
    /// Marker applicability and spread value types are checked semantically.
    ///
    /// # Errors
    ///
    /// Rejects labels on non-template calls, duplicate labels, labeled spreads,
    /// `name = value` in place of a label, malformed separators, and value errors.
    /// Unlabeled spreads remain syntactically valid. A failure may leave the
    /// attempted argument prefix consumed; callers own recovery and the closing delimiter.
    pub(super) fn parse_argument_list(
        &mut self,
        allows_template_labels: bool,
    ) -> Result<Vec<Argument>, ParseError> {
        let mut args = Vec::new();
        let mut labels = HashSet::new();

        while !self.check(&TokenKind::RParen) && !self.is_at_end() {
            let start = self.current_span();
            let labeled = if self.argument_label_start() {
                let label = self.parse_contextual_ident(KeywordOwner::DeclarationName)?;
                let label_span = label.span;
                if !allows_template_labels {
                    return Err(ParseError::from_id(
                        DiagnosticId::ParseLabeledActualNotTemplateCall,
                        ParseErrorKind::Expected,
                        label_span,
                    )
                    .with_arg("label", self.interner.resolve(label.name).to_owned()));
                }
                self.expect_issue(&TokenKind::Colon, DiagnosticId::ArgumentLabelSeparator)?;
                Some((label.name, label_span))
            } else {
                None
            };

            // Claim axis before access modes so one argument never records
            // both markers; the remaining expression still uses normal grammar.
            let axis = self.parse_axis_marker();
            let marker = if axis {
                None
            } else {
                self.parse_argument_marker()
            };
            let spread = self.eat_keyword_ident(TokenKind::Sparge);
            if let Some((_, label_span)) = labeled
                && spread
            {
                return Err(ParseError::from_id(
                    DiagnosticId::LabeledActualSpreadUnsupported,
                    ParseErrorKind::Expected,
                    label_span,
                ));
            }

            if self.argument_bind_start() {
                let bind_span = self.peek_at(1).span;
                let label = match self.peek().kind {
                    TokenKind::Ident(symbol) => self.interner.resolve(symbol).to_owned(),
                    TokenKind::Tag => "tag".to_owned(),
                    _ => String::new(),
                };
                return Err(ParseError::from_id(
                    DiagnosticId::LabelBindDistinction,
                    ParseErrorKind::Expected,
                    bind_span,
                )
                .with_arg("label", label)
                .with_arg("label_operator", ":")
                .with_arg("binding_operator", "="));
            }

            if let Some((label, label_span)) = labeled
                && !labels.insert(label)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::DuplicateTupleElementLabel,
                    ParseErrorKind::Expected,
                    label_span,
                )
                .with_arg("label", self.interner.resolve(label).to_owned()));
            }

            if self.at_retired_closure_head(true) {
                return Err(self.invalid_expression_error(DiagnosticId::ClosureHeadRetired));
            }
            let value = Box::new(self.parse_expression()?);
            let span = start.merge(self.previous_span());
            args.push(Argument {
                label: labeled.map(|(name, _)| name),
                is_spread: spread,
                marker,
                axis,
                value,
                span,
            });

            if !self.consume_item_separator(&TokenKind::RParen, "call_arguments")? {
                break;
            }
        }

        Ok(args)
    }

    /// Parse an optional contextual call-site access request into a `TypeMode`.
    ///
    /// Claims `De`, `Varia`, `Own`, or `Copy` keyword identities; `Varia` maps to
    /// `TypeMode::Mut`. The operand lookahead must succeed and must not see a
    /// compact-closure signature/body marker after the candidate parameter name.
    /// `None` consumes nothing; `Some(mode)` consumes only the marker word.
    fn parse_argument_marker(&mut self) -> Option<TypeMode> {
        let mode = if self.check_keyword_ident(TokenKind::De) {
            TypeMode::Ref
        } else if self.check_keyword_ident(TokenKind::Varia) {
            TypeMode::Mut
        } else if self.check_keyword_ident(TokenKind::Own) {
            TypeMode::Own
        } else if self.check_keyword_ident(TokenKind::Copy) {
            // Preserve the authored access request for semantic checking,
            // rather than treating the marker word as the argument value.
            TypeMode::Copy
        } else {
            return None;
        };
        if !self.marker_word_precedes_operand() {
            return None;
        }
        self.advance();
        Some(mode)
    }

    /// Parse an optional value-side marker (`copy x`, `own x`) at the start of
    /// an initializer or assignment right side.
    ///
    /// The word is a marker only when an operand follows, exactly as at a call
    /// argument (`copy` and `own` stay contextual: a binding named `copy` with
    /// no operand after it is still an identifier). `allowed` restricts the
    /// markers claimed here; `None` claims `copy` and `own` (declaration
    /// initializers), `Some(mode)` claims only that mode (assignment). The return
    /// value is the claimed mode, or `None` with no consumption when absent,
    /// disallowed, or not followed by a recognized operand. This helper cannot
    /// diagnose invalid marker usage; semantic checking sees the retained mode.
    pub(super) fn parse_value_marker(&mut self, allowed: Option<TypeMode>) -> Option<TypeMode> {
        let mode = if self.check_keyword_ident(TokenKind::Copy) {
            TypeMode::Copy
        } else if self.check_keyword_ident(TokenKind::Own) {
            TypeMode::Own
        } else {
            return None;
        };
        if allowed.is_some_and(|only| only != mode) || !self.marker_word_precedes_operand() {
            return None;
        }
        self.advance();
        Some(mode)
    }

    /// Parse the `axis` marker word before a call argument or a parameter
    /// type (`t.mean(axis 1)`, `axis int a`).
    ///
    /// Uses the same operand lookahead in parameter and argument lists, including
    /// the compact-closure exclusion. `true` consumes exactly the marker word;
    /// `false` consumes nothing, leaving an ordinary name available to the caller.
    /// This records syntax only; it does not validate the axis or parameter type.
    pub(super) fn parse_axis_marker(&mut self) -> bool {
        if !self.check_keyword_ident(TokenKind::Axis) || !self.marker_word_precedes_operand() {
            return false;
        }
        self.advance();
        true
    }

    /// Whether the marker word is followed by a recognized operand start rather
    /// than a candidate compact-closure head ending in `∴` or `→`.
    ///
    /// A negative integer literal counts as an operand when the sign is glued
    /// to the digits and separated from the word by whitespace (`axis -1`);
    /// `axis - 1` and `axis-1` stay a binary subtraction of the word. In that
    /// negative form the closure head sits after the integer (`peek_at(3)`).
    ///
    /// An identifier carrying an infix operator word (`vel`, `et`, `aut`) is not
    /// an operand start: it applies to the word itself (`copy vel 8`), which
    /// then stays an ordinary name.
    fn marker_word_precedes_operand(&self) -> bool {
        if matches!(self.peek_at(1).kind, TokenKind::Minus)
            && matches!(self.peek_at(2).kind, TokenKind::Integer(_))
        {
            let word = self.peek_at(0).span;
            let minus = self.peek_at(1).span;
            let integer = self.peek_at(2).span;
            return word.end < minus.start
                && minus.end == integer.start
                && !matches!(
                    self.peek_at(3).kind,
                    TokenKind::Therefore | TokenKind::Arrow
                );
        }
        // A glued bracket indexes the contextual name itself, rather than starting
        // an array operand for an access marker (`copy[0]` versus `copy [0]`).
        if matches!(self.peek_at(1).kind, TokenKind::LBracket)
            && self.peek_at(0).span.end == self.peek_at(1).span.start
        {
            return false;
        }
        // An identifier that carries an infix operator word (`vel`, `et`, `aut`)
        // continues the marker word's own expression (`copy coalesce 8`) rather
        // than opening its operand, so the word stays an ordinary name.
        let starts_operand = match self.peek_at(1).kind {
            TokenKind::Ident(_) => !self.is_infix_operator_ident_at(1),
            TokenKind::Tag
            | TokenKind::Integer(_)
            | TokenKind::Infinity
            | TokenKind::FloatText { .. }
            | TokenKind::MathAtom(_)
            | TokenKind::String(_)
            | TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::Sparge => true,
            _ => false,
        };
        starts_operand
            && !matches!(
                self.peek_at(2).kind,
                TokenKind::Therefore | TokenKind::Arrow
            )
    }

    /// Whether the identifier at `offset` is the coalesce or a logical operator word.
    fn is_infix_operator_ident_at(&self, offset: usize) -> bool {
        matches!(
            self.keyword_ident_at(offset),
            Some(TokenKind::Vel | TokenKind::Et | TokenKind::Aut)
        )
    }

    /// Recognize a label/name token followed by `:`, without claiming its keyword owner.
    fn argument_label_start(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && self.peek_at(1).kind == TokenKind::Colon
    }

    /// Recognize `name =` in an argument slot for the label-versus-binding diagnostic.
    fn argument_bind_start(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Ident(_) | TokenKind::Tag)
            && self.peek_at(1).kind == TokenKind::Eq
    }

    /// Read a possibly empty element list after `[`, leaving `]` to the caller.
    ///
    /// Spread elements hold expressions; a leading `_` is a structural inference
    /// hole with its own span rather than an identifier expression. Ordinary
    /// entries recurse through full expression grammar and keep source order.
    /// Separators are checked here, but EOF requires the caller's missing-close error.
    fn parse_array_elements(&mut self) -> Result<Vec<ArrayElement>, ParseError> {
        let mut elements = Vec::new();

        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            let marker = self.parse_value_marker(Some(TypeMode::Copy));
            if self.eat_keyword_ident(TokenKind::Sparge) {
                elements.push(ArrayElement::Spread {
                    marker,
                    expr: Box::new(self.parse_expression()?),
                });
            } else if marker.is_none() && matches!(self.peek().kind, TokenKind::Underscore(_)) {
                let span = self.current_span();
                self.advance();
                elements.push(ArrayElement::Infer(span));
            } else {
                elements.push(ArrayElement::Expr {
                    marker,
                    expr: Box::new(self.parse_expression()?),
                });
            }

            if !self.consume_item_separator(&TokenKind::RBracket, "array_elements")? {
                break;
            }
        }

        Ok(elements)
    }

    /// Parse the optional copy-with-changes source after a construction
    /// literal's closing `}`.
    ///
    /// Grammar sketch:
    ///
    /// ```text
    ///   construction-source := `ex` postfix-expr
    /// ```
    ///
    /// The source becomes the literal's last field (`ObjectKey::Spread`):
    /// every field the braces do not name is copied from it. The suffix must
    /// start on the closing brace's line, because a line-leading `ex` is the
    /// extraction statement (`ex p fixum x`). Exactly one source is legal, so
    /// a second same-line `ex` is `construction_source_repeated`.
    ///
    /// No suffix leaves `fields` unchanged. A successful suffix appends exactly
    /// one spread field with `value: None`; the source lives in the key payload.
    /// Postfix conversions are suppressed while parsing this source so a following
    /// `↦` belongs to the complete construction. The flag is restored before
    /// propagating any error, and no field is appended on failure.
    fn parse_construction_source(
        &mut self,
        fields: &mut Vec<ObjectField>,
    ) -> Result<(), ParseError> {
        if !self.check_keyword_ident(TokenKind::Ex) || self.raw_newline_before_next_word() {
            return Ok(());
        }
        let start = self.current_span();
        self.advance();
        let previous = self.conversion_postfix_enabled;
        self.conversion_postfix_enabled = false;
        let parsed_source = self.parse_postfix_inner();
        self.conversion_postfix_enabled = previous;
        let source = parsed_source?;
        if self.check_keyword_ident(TokenKind::Ex) && !self.raw_newline_before_next_word() {
            return Err(ParseError::from_id(
                DiagnosticId::ConstructionSourceRepeated,
                ParseErrorKind::Unexpected,
                self.current_span(),
            ));
        }
        let span = start.merge(self.previous_span());
        fields.push(ObjectField {
            key: ObjectKey::Spread(Box::new(source)),
            op: None,
            value: None,
            via: None,
            recovery: None,
            span,
        });
        Ok(())
    }

    /// Read construction fields after `{`, leaving the closing brace to the caller.
    ///
    /// Identifier keys may omit `← value` / `↤ value` / legacy `= value`; `value: None`
    /// records shorthand for later name resolution. Quoted and computed keys require a
    /// field-value separator and a value. Computed keys retain expressions, not evaluated
    /// property names. Duplicate keys are retained in source order for later checking,
    /// not rejected here. A trailing construction source is handled separately after the
    /// closing brace.
    fn parse_object_fields(&mut self) -> Result<Vec<ObjectField>, ParseError> {
        let mut fields = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let start = self.current_span();
            if let Some(error) = self.nested_await_refusal() {
                return Err(error);
            }

            // Construction copies use a trailing `ex source`, not a spread
            // field among overrides; keep the retired form's specific error.
            if self.check_keyword_ident(TokenKind::Sparge)
                && !Self::is_field_value_separator(&self.peek_at(1).kind)
            {
                return Err(ParseError::from_id(
                    DiagnosticId::ConstructionSpreadRemoved,
                    ParseErrorKind::Unexpected,
                    start,
                ));
            } else if let TokenKind::String(s) = self.peek().kind {
                self.advance();
                let op = self.expect_field_value_separator()?;
                let (value, via, recovery) = self.parse_field_init_value(op)?;
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::String(s),
                    op: Some(op),
                    value: Some(value),
                    via,
                    recovery,
                    span,
                });
            } else if self.check(&TokenKind::LBracket) {
                self.advance();
                let key_expr = Box::new(self.parse_expression()?);
                self.expect_issue(&TokenKind::RBracket, DiagnosticId::ComputedKeyEnd)?;
                let op = self.expect_field_value_separator()?;
                let (value, via, recovery) = self.parse_field_init_value(op)?;
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::Computed(key_expr),
                    op: Some(op),
                    value: Some(value),
                    via,
                    recovery,
                    span,
                });
            } else {
                let ident = self.parse_ident()?;
                if self.check(&TokenKind::ConversioShapedAssign) {
                    return Err(self.expected_expression_error(DiagnosticId::FieldValueSeparator));
                }
                let (op, value, via, recovery) = if let Some(op) = self.eat_field_value_separator()
                {
                    let (value, via, recovery) = self.parse_field_init_value(op)?;
                    (Some(op), Some(value), via, recovery)
                } else {
                    (None, None, None, None)
                };
                let span = start.merge(self.previous_span());
                fields.push(ObjectField {
                    key: ObjectKey::Ident(ident),
                    op,
                    value,
                    via,
                    recovery,
                    span,
                });
            }

            if !self.consume_item_separator(&TokenKind::RBrace, "object_fields")? {
                break;
            }
        }

        Ok(fields)
    }

    // JSON literal parser (bare `{` in expression position)
    //
    // The primary dispatch has already separated `name = value` fields from
    // quoted JSON members. This constant-only island does not call expression
    // grammar for values, so variables and Faber operators cannot leak into it.

    /// Parse a JSON object literal whose opening `{` has already been consumed.
    ///
    /// Caller has advanced past `{`; this method consumes the closing `}`.
    /// Returns a literal `ExprKind`, not an outer `Expr` or a runtime object
    /// construction. The caller supplies the outer ID/span. Nested values cannot
    /// reference bindings; malformed members and missing braces are errors.
    fn parse_json_literal(&mut self) -> Result<ExprKind, ParseError> {
        let members = self.parse_json_object_members()?;
        Ok(ExprKind::Literal(Literal::JsonValue(JsonValue::Object(
            members,
        ))))
    }

    /// Parse `"key": value` members and consume `}` after the opening `{`.
    ///
    /// Empty objects return an empty vector. Members retain source order and key
    /// spans; duplicate keys are not rejected here. The shared separator helper
    /// rejects missing/trailing commas, and EOF still requires a closing brace.
    fn parse_json_object_members(&mut self) -> Result<Vec<JsonMember>, ParseError> {
        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_at_end() {
            let key_span = self.current_span();
            let key = self.parse_json_key()?;
            self.expect_issue(&TokenKind::Colon, DiagnosticId::JsonKeySeparator)?;
            let value = self.parse_json_value()?;
            members.push(JsonMember {
                key_span,
                key,
                value,
            });
            if !self.consume_item_separator(&TokenKind::RBrace, "json_object_members")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBrace, DiagnosticId::JsonObjectEnd)?;
        Ok(members)
    }

    /// JSON keys must be quoted strings. Bare identifiers are rejected to keep
    /// JSON grammar unambiguous with Faber shorthand.
    fn parse_json_key(&mut self) -> Result<Symbol, ParseError> {
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match self.peek().kind {
            TokenKind::String(sym) => {
                self.advance();
                Ok(sym)
            }
            TokenKind::Ident(_) => Err(self.expected_expression_error(DiagnosticId::JsonQuotedKey)),
            _ => Err(self.expected_expression_error(DiagnosticId::JsonStringKey)),
        }
    }

    /// Parse one JSON value: object, array, string, number, `true`, `false`,
    /// `null`. These three wire spellings are matched literally as identifiers,
    /// independently of the Faber reader's boolean and null keyword spellings.
    ///
    /// Nested object members and array elements re-enter here, so the shared
    /// grammar-depth budget covers the island even though no nested Faber
    /// expression is parsed. Non-constant values return a structured error.
    fn parse_json_value(&mut self) -> Result<JsonValue, ParseError> {
        let start = self.current_span();
        self.nested(ParseErrorKind::ExpressionInvalid, start, |parser| {
            parser.parse_json_value_body()
        })
    }

    /// JSON value body beneath the depth guard in `parse_json_value`.
    ///
    /// Integer magnitudes must fit `i64`; arbitrary-size integers are rejected.
    /// Both floating token shapes become `Fractus`, without retaining authored
    /// numeric text. Registry keyword spellings and other names have distinct
    /// diagnostics.
    fn parse_json_value_body(&mut self) -> Result<JsonValue, ParseError> {
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match &self.peek().kind {
            TokenKind::LBrace => {
                self.advance();
                Ok(JsonValue::Object(self.parse_json_object_members()?))
            }
            TokenKind::LBracket => self.parse_json_array_value(),
            TokenKind::String(sym) => {
                let sym = *sym;
                self.advance();
                Ok(JsonValue::String(sym))
            }
            TokenKind::Integer(n) => {
                let n = *n;
                self.advance();
                // JSON numbers keep a signed i64 wire contract; the u64
                // magnitude crosses only through this checked boundary.
                let n = i64::try_from(n)
                    .map_err(|_| self.json_unexpected_error(DiagnosticId::JsonIntegerOverflow))?;
                Ok(JsonValue::Int(n))
            }
            TokenKind::BigInteger(_) => {
                Err(self.json_unexpected_error(DiagnosticId::JsonIntegerOverflow))
            }
            TokenKind::FloatText { value, .. } => {
                let n = *value;
                self.advance();
                Ok(JsonValue::Float(n))
            }
            TokenKind::Minus => self.parse_json_negative_number(),
            TokenKind::Ident(sym) => {
                let sym = *sym;
                let text = self.interner.resolve(sym).to_owned();
                self.advance_non_keyword();
                match text.as_str() {
                    "true" => Ok(JsonValue::Bool(true)),
                    "false" => Ok(JsonValue::Bool(false)),
                    "null" => Ok(JsonValue::Null),
                    _ if lookup_keyword_spec(&text).is_some() => {
                        // A Faber keyword leaked into a JSON island — tokenless
                        // keywords like `verum` arrive as identifiers. JSON
                        // values use wire tokens `true`/`false`/`null`.
                        Err(self.json_unexpected_error(DiagnosticId::JsonFaberKeywordValue))
                    }
                    _ => Err(self.json_unexpected_error(DiagnosticId::JsonUnknownIdentifierValue)),
                }
            }
            _ => Err(self.json_unexpected_error(DiagnosticId::ExpectedJsonValue)),
        }
    }

    /// Consume a nested JSON array starting on `[`, including its closing `]`.
    ///
    /// Empty arrays return an empty vector; nested values preserve source order.
    /// This is called only within the JSON island. A root expression beginning
    /// with `[` uses the Faber array parser, not this constant-value production.
    fn parse_json_array_value(&mut self) -> Result<JsonValue, ParseError> {
        self.advance();
        let mut elements = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.is_at_end() {
            elements.push(self.parse_json_value()?);
            if !self.consume_item_separator(&TokenKind::RBracket, "json_array_elements")? {
                break;
            }
        }
        self.expect_issue(&TokenKind::RBracket, DiagnosticId::JsonArrayEnd)?;
        Ok(JsonValue::Array(elements))
    }

    /// Parse a negative JSON number with the cursor on `Minus`.
    ///
    /// The next token must be integer or floating-point syntax; trivia between
    /// sign and magnitude is skipped as usual. Integer magnitude is converted
    /// to `i64` before negation, so the current implementation rejects `2^63`
    /// even though its negation is `i64::MIN`. Larger integer tokens are refused
    /// rather than wrapped; floating values are negated without a range check.
    fn parse_json_negative_number(&mut self) -> Result<JsonValue, ParseError> {
        self.advance();
        if let Some(error) = self.nested_await_refusal() {
            return Err(error);
        }
        match &self.peek().kind {
            TokenKind::Integer(n) => {
                let n = *n;
                self.advance();
                // The magnitude must fit the signed JSON wire domain. The
                // i64::MIN magnitude (2^63) is rejected rather than wrapped.
                let n = i64::try_from(n)
                    .map_err(|_| self.json_unexpected_error(DiagnosticId::JsonIntegerUnderflow))?;
                Ok(JsonValue::Int(-n))
            }
            TokenKind::BigInteger(_) => {
                Err(self.json_unexpected_error(DiagnosticId::JsonIntegerUnderflow))
            }
            TokenKind::FloatText { value, .. } => {
                let n = -*value;
                self.advance();
                Ok(JsonValue::Float(n))
            }
            _ => Err(self.json_unexpected_error(DiagnosticId::ExpectedJsonNumberAfterMinus)),
        }
    }

    /// Build an `Unexpected` diagnostic at the current token with a stable JSON issue key.
    fn json_unexpected_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Unexpected, self.current_span())
    }

    /// Finish `_ { field = value, … }` (or the bare `{ … }` form) once the
    /// opening brace is consumed: fields, closing brace, and the `Verte` node
    /// with an `Infer` target. `bare` is `true` for the bare literal, whose
    /// type slot was left out; that records `TypeFormLevel::BARE_LITERAL` so
    /// the checker can default it to a record, while the explicit `_ { … }`
    /// hole keeps `TypeFormLevel::LONG` and no bare-literal default.
    fn finish_inferred_field_constructor(
        &mut self,
        hole_span: Span,
        bare: bool,
    ) -> Result<ExprKind, ParseError> {
        let mut fields = self.parse_object_fields()?;
        self.expect_issue(
            &TokenKind::RBrace,
            DiagnosticId::InferredFieldConstructorEnd,
        )?;
        self.parse_construction_source(&mut fields)?;
        let object = Expr {
            id: self.next_id(),
            kind: ExprKind::Object(ObjectExpr { fields }),
            span: hole_span.merge(self.previous_span()),
        };
        let ty = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Infer,
            builtin_head: None,
            span: hole_span,
            form: if bare {
                TypeFormLevel::BARE_LITERAL
            } else {
                TypeFormLevel::LONG
            },
            iuncta_label: None,
        };
        Ok(ExprKind::Ascribe(AscribeExpr {
            expr: Box::new(object),
            ty,
        }))
    }

    /// Keyed-entries lookahead for the `{` at the cursor: the first member
    /// token is a quoted key followed by `:`. That is JSON member grammar, so
    /// the block is the bare literal of the stated keyed constructor; the
    /// `name = value` field form stays with the typed-constructor lookahead.
    fn looks_like_keyed_constructor_entries(&self) -> bool {
        matches!(self.peek().kind, TokenKind::LBrace)
            && matches!(self.peek_at(1).kind, TokenKind::String(_))
            && matches!(self.peek_at(2).kind, TokenKind::Colon)
    }

    /// Empty braces after an iteration source introduce its body, not an empty
    /// typed constructor. Parentheses preserve an empty constructor in that slot.
    fn empty_brace_starts_loop_body(&self) -> bool {
        self.sort_body_barred_at == Some(self.expression_contexts)
            && self.check(&TokenKind::LBrace)
            && self.peek_at(1).kind == TokenKind::RBrace
    }

    /// Whether the current expression depth reserves `{` for an enclosing
    /// statement's body block (`if`, `while`, `for`, `switch`, `guard`).
    fn typed_constructor_brace_barred(&self) -> bool {
        self.block_brace_barred_at == Some(self.expression_contexts)
    }

    /// Whether a token is a legal runtime construction field-value separator:
    /// canonical `←`, conversion-directed `↤`, or legacy `=`.
    fn is_field_value_separator(kind: &TokenKind) -> bool {
        matches!(
            kind,
            TokenKind::Assign | TokenKind::ConversioAssign | TokenKind::Eq
        )
    }

    /// Consume a runtime construction field-value separator (`←`, `↤`, or legacy `=`)
    /// if present at the cursor.
    fn eat_field_value_separator(&mut self) -> Option<FieldInitOp> {
        let op = match self.peek().kind {
            TokenKind::Assign => FieldInitOp::Assign,
            TokenKind::ConversioAssign => FieldInitOp::ConversionAssign,
            TokenKind::Eq => FieldInitOp::LegacyEq,
            _ => return None,
        };
        self.advance();
        Some(op)
    }

    /// Apply field-list lookahead at the current brace, without consuming it.
    fn looks_like_typed_constructor_fields(&self) -> bool {
        self.looks_like_typed_constructor_fields_at(0)
    }

    /// Test field-list starts after an assumed `{` at non-trivia offset `brace`.
    ///
    /// The caller must establish the brace. This only inspects the following
    /// tokens: empty braces, a retired spread, or an identifier/string plus
    /// `←`, `↤`, or legacy `=`. A field followed by `↞` also claims the block
    /// here so it is rejected as a field initializer, not split into a separate block.
    /// Lookahead is narrower than
    /// `parse_object_fields`, which can parse shorthand and computed keys after
    /// constructor dispatch has committed.
    fn looks_like_typed_constructor_fields_at(&self, brace: usize) -> bool {
        // A leading `sparge` routes here so retired construction spread gets
        // its named diagnostic instead of a generic parse error.
        matches!(self.peek_at(brace + 1).kind, TokenKind::RBrace)
            || self.keyword_ident_at(brace + 1) == Some(TokenKind::Sparge)
            || matches!(
                self.peek_at(brace + 1).kind,
                TokenKind::Ident(_) | TokenKind::String(_)
            ) && (Self::is_field_value_separator(&self.peek_at(brace + 2).kind)
                || self.peek_at(brace + 2).kind == TokenKind::ConversioShapedAssign)
    }

    /// Require and consume `←`, `↤`, or legacy `=` for a construction field;
    /// `:` is not an alias.
    fn expect_field_value_separator(&mut self) -> Result<FieldInitOp, ParseError> {
        if let Some(op) = self.eat_field_value_separator() {
            return Ok(op);
        }

        Err(self.expected_expression_error(DiagnosticId::FieldValueSeparator))
    }

    /// Parse the RHS (plus optional `via` / `⊥` tails on `↤`) of one runtime
    /// construction field initializer.
    fn parse_field_init_value(
        &mut self,
        op: FieldInitOp,
    ) -> Result<(Box<Expr>, Option<PolicyClause>, Option<Box<Expr>>), ParseError> {
        if !matches!(op, FieldInitOp::ConversionAssign) {
            return Ok((Box::new(self.parse_expression()?), None, None));
        }
        let start = self.current_span();
        if self.expression_contexts == 0 {
            self.folded_operators = 0;
        }
        let previous_conversion_postfix_enabled = self.conversion_postfix_enabled;
        let previous_allows_via = self.conversion_rhs_allows_via_at;
        self.conversion_postfix_enabled = true;
        self.expression_contexts = self.expression_contexts.saturating_add(1);
        self.conversion_rhs_allows_via_at = Some(self.expression_contexts);
        let value_result = self.nested(
            ParseErrorKind::ExpressionInvalid,
            start,
            Self::parse_assignment_open,
        );
        self.expression_contexts = self.expression_contexts.saturating_sub(1);
        self.conversion_rhs_allows_via_at = previous_allows_via;
        self.conversion_postfix_enabled = previous_conversion_postfix_enabled;
        let value = Box::new(value_result?);

        if self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let via = self.parse_policy_clause()?;
        if via.is_some() && self.check(&TokenKind::ExitArrow) {
            return Err(self.invalid_expression_error(DiagnosticId::RecoveryUsesExitArrow));
        }
        let recovery = self.parse_inline_default()?;
        if self.check(&TokenKind::UpTack) {
            return Err(self.invalid_expression_error(DiagnosticId::DefaultRequiresFailable));
        }
        Ok((value, via, recovery))
    }

    /// Parse `< typeArgument (, typeArgument)* >` after the opening `<` has been consumed.
    ///
    /// Uses `parse_explicit_type_argument`: bare names and bare natural literals
    /// retain `Type` shape, while explicit size lifts, shape tuples, and size
    /// arithmetic retain `Size` shape. The list is nonempty and this helper
    /// consumes `>`; missing/trailing separators or malformed arguments are errors.
    /// The speculative caller, not this helper, decides whether `(` follows.
    fn finish_type_args_list(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        let mut args = Vec::new();
        loop {
            args.push(self.parse_explicit_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }

        self.expect_issue(&TokenKind::GtAscii, DiagnosticId::CallTypeArgumentsEnd)?;
        Ok(args)
    }

    /// Parse a generic-head argument list `< arg (, arg)* >` for an applied
    /// constructor head (`Gen<3> { … }`).
    ///
    /// Mirrors generic-head parsing in type position: natural literals, shape
    /// tuples, explicit size lifts, and size arithmetic keep `Size` shape; other
    /// arguments keep `Type` shape. The list must be nonempty and consumes both
    /// angle delimiters. A constructor caller may discard errors speculatively.
    fn parse_constructor_type_args(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        self.expect_issue(
            &TokenKind::LtAscii,
            DiagnosticId::ConstructorTypeArgumentsStart,
        )?;
        let mut args = Vec::new();
        loop {
            args.push(self.parse_type_argument()?);
            if !self.consume_item_separator(&TokenKind::GtAscii, "type_arguments")? {
                break;
            }
        }
        self.expect_issue(
            &TokenKind::GtAscii,
            DiagnosticId::ConstructorTypeArgumentsEnd,
        )?;
        Ok(args)
    }

    /// Parse required call-site type arguments after speculative `<` lookahead.
    ///
    /// Consumes `<`, a nonempty argument list, and `>`. The postfix loop must
    /// separately check for `(` before committing; this helper does not require
    /// or consume the call opener. Errors are eligible for that caller's rollback.
    fn parse_call_type_args(&mut self) -> Result<Vec<GenericArgExpr>, ParseError> {
        if !self.eat(&TokenKind::LtAscii) {
            return Err(self.expected_expression_error(DiagnosticId::CallTypeArgsStart));
        }
        self.finish_type_args_list()
    }

    /// Build an `Expected` diagnostic at the current token without consuming input.
    fn expected_expression_error(&self, id: DiagnosticId) -> ParseError {
        ParseError::from_id(id, ParseErrorKind::Expected, self.current_span())
    }

    /// Parse the claimed `scriptum("template", args...)` builtin without formatting it.
    ///
    /// The template must be a string token; subsequent positional expressions
    /// require commas and no trailing comma is accepted. Empty `args` means only
    /// the template was authored. The original keyword symbol is retained for
    /// presentation; template placeholder/argument agreement is checked later.
    fn parse_format_call_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return Err(self.expected_expression_error(DiagnosticId::ExpectedFormatExpression));
        };
        self.expect_keyword_ident(TokenKind::Scriptum)?;
        self.expect_issue(&TokenKind::LParen, DiagnosticId::ScriptumStart)?;

        let template = self.parse_string()?;

        let mut args = Vec::new();
        loop {
            if !self.eat(&TokenKind::Comma) {
                if self.starts_item_list_entry() {
                    return Err(ParseError::from_id(
                        DiagnosticId::ItemListMissingSeparator,
                        ParseErrorKind::Expected,
                        self.current_span(),
                    )
                    .with_arg("family", "item_list")
                    .with_arg("position", "scriptum_arguments")
                    .with_arg("expected", "comma between items"));
                }
                break;
            }
            let comma_span = self.previous_span();
            if self.check(&TokenKind::RParen) {
                return Err(ParseError::from_id(
                    DiagnosticId::ItemListTrailingComma,
                    ParseErrorKind::Expected,
                    comma_span,
                )
                .with_arg("family", "item_list")
                .with_arg("position", "scriptum_arguments"));
            }
            args.push(self.parse_expression()?);
        }

        self.expect_issue(&TokenKind::RParen, DiagnosticId::ScriptumEnd)?;

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::FormatCall(FormatCallExpr {
                symbol,
                template,
                args,
            }),
            span,
        })
    }

    /// FABER-2-SUNSET: the line-input form is deprecated; bare `lege` remains.
    /// Parse bare `lege`/`lineam` input syntax without performing input.
    ///
    /// Records the original keyword symbol and whether the line form was used.
    /// No parentheses are consumed here; any following call syntax belongs to
    /// the ordinary postfix loop. An unclaimed head returns an expected-word error.
    fn parse_read_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.current_span();
        let TokenKind::Ident(symbol) = self.peek().kind else {
            return Err(self.expected_expression_error(DiagnosticId::ExpectedReadLineExpression));
        };
        let mut line_leading_trivia = Vec::new();
        let line = if self.eat_keyword_ident(TokenKind::Lineam) {
            true
        } else if self.eat_keyword_ident(TokenKind::Lege) {
            // `lege` takes `lineam` as an optional suffix: `lege lineam` is
            // one line read, bare `lege` reads all remaining input. Dropping
            // the suffix made `lege lineam` parse as a bare `lege` whose
            // first read claimed all of stdin.
            if self.options.edition < radix_diagnostics::Edition::Hyginus
                && self.check_keyword_ident(TokenKind::Lineam)
            {
                if let Some(comment) = self.parse_inline_comment() {
                    line_leading_trivia.push(radix_syntax::Trivia::CommentLine(comment));
                }
                line_leading_trivia.extend(self.parse_leading_trivia());
                self.eat_keyword_ident(TokenKind::Lineam)
            } else {
                false
            }
        } else {
            return Err(ParseError::from_id(
                DiagnosticId::LegeLineam,
                ParseErrorKind::Expected,
                self.current_span(),
            )
            .with_arg("lege", self.keyword_surface(radix_lexer::KeywordId::Lege))
            .with_arg(
                "lineam",
                self.keyword_surface(radix_lexer::KeywordId::Lineam),
            ));
        };

        let span = start.merge(self.previous_span());
        let id = self.next_id();
        Ok(Expr {
            id,
            kind: ExprKind::Read(ReadExpr {
                symbol,
                is_line: line,
                line_leading_trivia,
                span,
            }),
            span,
        })
    }
}

#[cfg(test)]
#[path = "expr_test.rs"]
mod tests;

#[cfg(test)]
#[path = "coalesce_glyph_test.rs"]
mod coalesce_glyph_test;
