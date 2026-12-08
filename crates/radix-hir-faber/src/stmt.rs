//! Statement, block-content, and conditional-arm emission for HIR-to-Faber source output.
//!
//! `module`, `decl`, `expr`, and `pattern` supply analyzed blocks and statements together
//! with the module name table, output keyword surface, and installed presentation facts.
//! These helpers append normalized source to a shared writer; they neither analyze HIR nor
//! execute it. Symbols, type sites, and trivia owners must belong to the generator's arenas.
//!
//! Block-content writers preserve statement order and print a tail at most once; their callers
//! own braces, indentation, and structural-end trivia. Compact-form gates inspect shape and,
//! where implemented, attached trivia because compact syntax has no comment slots. Authored
//! guards and destructuring also require presentation witnesses from their callers/context.
//! Runtime-provided locals are omitted from statement runs, not reconstructed as user bindings.
//!
//! Most helpers are infallible text writers or shape probes returning `None`/`false` on refusal.
//! Type-rendering failures are deferred to `module::FaberCodegen::generate`, which discards
//! buffered output on error. There is no filesystem access, process launch, or diagnostic I/O;
//! expression precedence and literal spelling remain owned by `ops`, `expr`, and `literal`.

use crate::state::DefWitnessFlags;
use crate::surface::KeywordSurface;
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal,
    HirOwnerRef, HirStatement, HirStatementKind, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::{Primitive, Type};

impl super::FaberCodegen<'_> {
    /// Emit an authored fac header's runtime marker followed by its disciplines.
    pub(super) fn write_fac_modifiers(
        &self,
        block: &HirBlock,
        loop_header: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(kind) = block
            .breakable
            .filter(|kind| !loop_header || kind.is_loop_marker())
            .and_then(radix_hir::HirBreakableKind::fac_modifier_id)
        {
            writer.write(" ");
            writer.write(surface.contextual_keyword(kind));
        }
        for (enabled, keyword) in [
            (block.discipline.pure, radix_lexer::KeywordId::Purus),
            (block.discipline.readonly, radix_lexer::KeywordId::Immutata),
            (block.discipline.r#static, radix_lexer::KeywordId::Generis),
        ] {
            if enabled {
                writer.write(" ");
                writer.write(surface.contextual_keyword(keyword));
            }
        }
    }

    /// Borrow the body statements and condition of a recognized `fac ... dum` loop.
    ///
    /// Delegates to [`HirBlock::fac_dum_parts`] and excludes its synthesized trailing break
    /// test. `None` means the structural shape does not match; this does not inspect trivia
    /// or prove authored origin, so callers must supply the intended normalized loop block.
    pub(super) fn as_fac_loop<'a>(
        &self,
        block: &'a HirBlock,
    ) -> Option<(&'a [HirStatement], &'a HirExpression)> {
        block.fac_dum_parts().map(|(body, _, cond)| (body, cond))
    }

    /// Return an eligible compact-return value: either a sole tail or a sole `redde value`.
    ///
    /// A block with no statements returns its optional tail; otherwise only one valued
    /// `redde` statement with no tail qualifies. Empty blocks, bare returns, and mixed or
    /// multiple-statement forms return `None`. This checks shape only; `ergo_return_expr`
    /// also checks attached trivia. Value-conditional emission uses the stricter
    /// `tail_expression` probe so an explicit return is never discarded.
    pub(super) fn return_expr<'a>(&self, block: &'a HirBlock) -> Option<&'a HirExpression> {
        if block.statements.is_empty() {
            return block.expr.as_deref();
        }
        if block.expr.is_some() || block.statements.len() != 1 {
            return None;
        }
        match &block.statements[0].kind {
            HirStatementKind::Return(Some(expr)) | HirStatementKind::ReduceNext(expr) => Some(expr),
            _ => None,
        }
    }

    /// Return the bare tail expression of a block, if any.
    ///
    /// Unlike `return_expr`, a `redde` statement is not
    /// eligible. The compact `c ✓ a ✗ b` expression form has no
    /// statement slot, so a branch whose value is an explicit `redde` must stay
    /// in the statement chain (`ergo redde`): compressing it into a bare
    /// expression drops the return and the re-emitted function no longer
    /// terminates (SEM033 on re-check).
    pub(super) fn tail_expression<'a>(&self, block: &'a HirBlock) -> Option<&'a HirExpression> {
        if block.statements.is_empty() {
            return block.expr.as_deref();
        }
        None
    }

    /// Compact `ergo redde` gate: the eligible return expression when the
    /// candidate block is a single-expression return shape with no attached
    /// trivia on its statements or structural end. Comment-bearing blocks
    /// stay braced (compact joints have no comment slot). Sharing one lookup
    /// between the gate and the emission keeps them from drifting.
    pub(super) fn ergo_return_expr<'a>(&self, block: &'a HirBlock) -> Option<&'a HirExpression> {
        if self.presentation.trivia.block_has_trivia(block) {
            return None;
        }
        self.return_expr(block)
    }

    /// Emit a block's structural-end trivia immediately before its closing
    /// brace. Synthesized blocks (no authored end) render nothing.
    pub(super) fn write_block_end_trivia(&self, block: &HirBlock, writer: &mut CodeWriter) {
        if let Some(end) = &block.end
            && let Some(trivia) = self.presentation.trivia.for_anchor(&end.id)
        {
            crate::trivia::write_leading_trivia(trivia, self.interner, writer);
        }
    }

    /// Detect an else-block that is semantically a `sin` branch.
    ///
    /// HIR nests `else if` as an else block whose tail expression is another
    /// conditional. The canonical Faber backend flattens that shape back into a
    /// `sin` chain when there are no extra statements to preserve. Returns `None` for
    /// missing/non-conditional tails or a then-arm handler. This is a structural probe only;
    /// it does not check trivia on the wrapper block or its conditional tail.
    pub(super) fn as_sin_branch<'a>(
        &self,
        block: &'a HirBlock,
    ) -> Option<(&'a HirExpression, &'a HirBlock, Option<&'a HirBlock>)> {
        if !block.statements.is_empty() {
            return None;
        }

        let expr = block.expr.as_ref()?;
        if let HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } = &expr.kind
        {
            Some((cond, then_block, else_block.as_ref()))
        } else {
            None
        }
    }

    /// Write a full `si`/`sin`/`secus` statement chain.
    ///
    /// The chain is syntactic normalization only: every `sin` comes from a
    /// nested conditional else-tail, and any else-block that does not fit that
    /// exact shape remains a terminal `secus` block. An optional `cape` handler
    /// is written before the `sin`/`secus` chain — cape belongs to the then-block,
    /// not after else. `None` means no handler or no else branch, respectively. This writes
    /// neither leading statement trivia nor a final newline; callers own both. Chain probes
    /// inspect shape, not authored origin or wrapper-block trivia.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_si_chain(
        &self,
        cond: &HirExpression,
        then_block: &HirBlock,
        catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Si));
        writer.write(" ");
        self.write_expr(cond, names, surface, writer);
        self.write_si_branch_body(then_block, names, surface, writer);

        if let Some(catch) = catch {
            self.write_arm_cape(catch, names, surface, writer);
        }

        let mut next_else = else_block;
        while let Some(block) = next_else {
            writer.newline();
            self.write_continuation_trivia(block, writer);
            if let Some((sin_cond, sin_then, sin_catch, sin_else)) = self.as_sin_arm(block) {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Sin));
                writer.write(" ");
                self.write_expr(sin_cond, names, surface, writer);
                self.write_si_branch_body(sin_then, names, surface, writer);
                if let Some(sin_catch) = sin_catch {
                    self.write_arm_cape(sin_catch, names, surface, writer);
                }
                next_else = sin_else;
            } else if let Some((body, else_catch)) = self.as_secus_arm_catch(block) {
                // The handled body is the authored arm block itself; bracing
                // it keeps the handler attached to the `secus` arm instead of
                // compacting the synthetic tail into `ergo redde fac …`.
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Secus));
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_block(body, names, surface, writer);
                    self.write_block_end_trivia(body, writer);
                });
                writer.write("}");
                self.write_arm_cape(else_catch, names, surface, writer);
                break;
            } else {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Secus));
                self.write_si_branch_body(block, names, surface, writer);
                break;
            }
        }
    }

    /// Write an arm-attached `cape` clause on its own line after the arm body.
    fn write_arm_cape(
        &self,
        catch: &HirCatch,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.newline();
        if self
            .presentation
            .trivia
            .for_continuation_def(catch.binding_def_id)
            .is_some()
        {
            writer.newline();
            self.write_cape_continuation_trivia(catch, writer);
        }
        writer.write(surface.keyword(TokenKind::Cape));
        writer.write(" ");
        self.write_cape_block_named(
            &catch.body,
            Some(catch.binding_name),
            names,
            surface,
            writer,
        );
    }

    /// Detect an else-block that is a `sin` arm, with or without its own
    /// arm-attached `cape` handler.
    ///
    /// Unlike `as_sin_branch` (the compact `c ✓ a ✗ b`
    /// gate, which has no handler slot), the statement chain can carry a
    /// per-arm `cape`, so a nested conditional with `then_catch` still
    /// flattens to `sin cond { … } cape err { … }`.
    #[allow(clippy::type_complexity)]
    fn as_sin_arm<'a>(
        &self,
        block: &'a HirBlock,
    ) -> Option<(
        &'a HirExpression,
        &'a HirBlock,
        Option<&'a HirCatch>,
        Option<&'a HirBlock>,
    )> {
        if !block.statements.is_empty() {
            return None;
        }
        let expr = block.expr.as_ref()?;
        if let HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } = &expr.kind
        {
            Some((cond, then_block, then_catch.as_deref(), else_block.as_ref()))
        } else {
            None
        }
    }

    /// Detect a `secus { … } cape err { … }` arm.
    ///
    /// Lowering wraps a handled else-arm as a block whose only content is a
    /// tail `Handled` expression over the authored arm block. The authored
    /// arm block never carries a tail expression, which separates it from a
    /// `fac` statement (whose `Handled` body wraps a tail `Block`/`Loop`)
    /// and from an authored `secus { fac { … } cape … }` (a statement, not a
    /// tail). `None` means one of these structural checks failed; the wrapper's trivia is
    /// not part of the probe.
    fn as_secus_arm_catch<'a>(&self, block: &'a HirBlock) -> Option<(&'a HirBlock, &'a HirCatch)> {
        if !block.statements.is_empty() {
            return None;
        }
        let expr = block.expr.as_ref()?;
        let HirExpressionKind::Handled { body, catch } = &expr.kind else {
            return None;
        };
        if body.expr.is_some() {
            return None;
        }
        Some((body, catch))
    }

    /// Re-sugar a guard-desugared conditional back to `requirit`/`reice`.
    ///
    /// Requires the then-block to be exactly one `iace` statement with no tail
    /// and no authored trivia (compact guards have no comment slot). The
    /// negated condition marks `requirit`; the plain condition marks `reice`.
    /// The caller must separately check the guard presentation witness, absence of an else,
    /// and absence of a then handler. Returns `false` without writing when the shape/trivia
    /// gate fails, leaving ordinary conditional emission to the caller; `true` writes the
    /// guard without a final newline. The shape alone is not proof of authored guard syntax.
    pub(super) fn write_guard_stmt(
        &self,
        cond: &HirExpression,
        then_block: &HirBlock,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        if then_block.expr.is_some() || then_block.statements.len() != 1 {
            return false;
        }
        if self.presentation.trivia.block_has_trivia(then_block) {
            return false;
        }
        let HirStatementKind::Expr(expr) = &then_block.statements[0].kind else {
            return false;
        };
        let HirExpressionKind::Throw(error) = &expr.kind else {
            return false;
        };

        if let HirExpressionKind::Unary(radix_hir::HirUnOp::Not, inner) = &cond.kind {
            writer.write(surface.keyword(TokenKind::Requirit));
            writer.write(" ");
            self.write_expr(inner, names, surface, writer);
        } else {
            writer.write(surface.keyword(TokenKind::Reice));
            writer.write(" ");
            self.write_expr(cond, names, surface, writer);
        }
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Iace));
        writer.write(" ");
        self.write_expr(error, names, surface, writer);
        true
    }

    /// Try to write a conditional expression as the value conditional
    /// `ubi c ergo a secus b` (en `when c then a else b`), in the reader locale's
    /// spelling of the three words.
    ///
    /// Returns `false` without writing when either branch lacks a trivia-free bare tail,
    /// the else is absent, or the else continues a conditional chain. On success, writes
    /// the condition at the `aut` tier and both arms as open tails (the `ergo` and `secus`
    /// words delimit them, so no arm takes grouping from a following operator) with no
    /// trailing newline. Glyph input re-emits in this prefix form.
    /// The caller must ensure the conditional has no arm handler: this form has no handler slot.
    pub(super) fn write_check_ballot(
        &self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let Some((then_expr, else_expr)) = self.check_ballot_branches(then_block, else_block)
        else {
            return false;
        };

        writer.write(surface.keyword(TokenKind::Ubi));
        writer.write(" ");
        self.write_expr_prec(cond, 1, names, surface, writer);
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Ergo));
        writer.write(" ");
        self.write_expr_prec(then_expr, 1, names, surface, writer);
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Secus));
        writer.write(" ");
        self.write_expr_prec(else_expr, 1, names, surface, writer);
        true
    }

    /// Return both branch values when a conditional fits the value conditional.
    ///
    /// Each branch must be a bare tail expression with no indexed trivia on its immediate
    /// statements, tail owner, or structural end; comment-bearing branches stay braced.
    /// Returns `None` for an absent else, an ineligible branch, or a continuing else-if chain.
    /// A branch whose value is an explicit `redde` statement would lose its
    /// return in the expression form (see `tail_expression`),
    /// and an else branch that is itself a `sin` conditional would nest.
    pub(super) fn check_ballot_branches<'a>(
        &self,
        then_block: &'a HirBlock,
        else_block: Option<&'a HirBlock>,
    ) -> Option<(&'a HirExpression, &'a HirExpression)> {
        let else_block = else_block?;
        if self.presentation.trivia.block_has_trivia(then_block)
            || self.presentation.trivia.block_has_trivia(else_block)
            || self.as_sin_branch(else_block).is_some()
        {
            return None;
        }
        Some((
            self.tail_expression(then_block)?,
            self.tail_expression(else_block)?,
        ))
    }

    /// Append a branch as compact `ergo redde` when eligible, otherwise as a braced block.
    ///
    /// The compact gate requires one return/tail expression and no indexed block trivia.
    /// Braced output owns indentation and structural-end trivia; neither form adds a final
    /// newline after its last token. The enclosing chain owns the branch keyword and handlers.
    pub(super) fn write_si_branch_body(
        &self,
        block: &HirBlock,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(return_expr) = self.ergo_return_expr(block) {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ergo));
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
            writer.write(" ");
            self.write_expr(return_expr, names, surface, writer);
            return;
        }

        writer.writeln(" {");
        writer.indented(|writer| {
            self.write_block(block, names, surface, writer);
            self.write_block_end_trivia(block, writer);
        });
        writer.write("}");
    }

    /// Write a `cape` handler body, using `binding_name` when HIR carries it
    /// outside the block's leading local (structured `fac`/`cape` forms).
    ///
    /// With `None`, the first local's name is used when present, otherwise `_` is emitted.
    /// Only a leading `runtime_provided` local is skipped: an authored first local remains
    /// in the handler body. Writes the binder and braces, tail, and block-end trivia, but not
    /// the `cape` keyword or a final newline. The caller must have emitted the handler keyword.
    pub(super) fn write_cape_block_named(
        &self,
        block: &HirBlock,
        binding_name: Option<Symbol>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // Only the synthetic runtime-provided binding local is skipped. A
        // `cape err { … }` handler whose first authored statement is a real
        // local (`sit text c ← …`) must keep it — skipping on "first
        // statement is a local" alone dropped authored bindings.
        let skip_binding_local = block.statements.first().is_some_and(
            |stmt| matches!(&stmt.kind, HirStatementKind::Local(local) if local.runtime_provided),
        );
        let name = binding_name.or_else(|| {
            block.statements.first().and_then(|stmt| match &stmt.kind {
                HirStatementKind::Local(local) => Some(local.name),
                _ => None,
            })
        });

        if let Some(name) = name {
            writer.write(&self.symbol_to_string(name));
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_stmts(
                    &block.statements[usize::from(skip_binding_local)..],
                    names,
                    surface,
                    writer,
                );
                if let Some(expr) = &block.expr {
                    self.write_expr(expr, names, surface, writer);
                    writer.newline();
                }
                self.write_block_end_trivia(block, writer);
            });
            writer.write("}");
            return;
        }

        writer.writeln("_ {");
        writer.indented(|writer| {
            self.write_block(block, names, surface, writer);
            self.write_block_end_trivia(block, writer);
        });
        writer.write("}");
    }

    /// Emit a block's statements followed by its tail expression, if present.
    ///
    /// Tail expressions stay as expression statements because this backend emits normalized
    /// source text, not lowered target-language control flow. An absent tail writes nothing
    /// after the statements. Each rendered statement/tail ends with a newline. Callers own
    /// braces, indentation, and structural-end trivia; this helper writes only the contents.
    pub(super) fn write_block(
        &self,
        block: &HirBlock,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_block_from(block, 0, names, surface, writer);
    }

    /// Emit a block starting at statement `start` (a loop binder may already
    /// own the leading destructuring run), followed by its tail expression.
    ///
    /// `start == block.statements.len()` prints only a present tail and its leading trivia.
    /// No braces, indentation scope, or structural-end trivia are added here.
    ///
    /// # Panics
    ///
    /// Panics if `start` exceeds the number of statements; callers must supply a valid
    /// slice boundary, including when a preceding loop binder consumed a lowered run.
    pub(super) fn write_block_from(
        &self,
        block: &HirBlock,
        start: usize,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let preceding_block = self.write_stmts(&block.statements[start..], names, surface, writer);
        if let Some(expr) = &block.expr {
            let separate = preceding_block;
            if separate {
                writer.newline();
            } else if self.presentation.trivia.for_hir(expr.id).is_none() {
                self.write_authored_blank_line(expr.id, start < block.statements.len(), writer);
            }
            self.write_statement_trivia_at_boundary(
                expr.id,
                separate || start == block.statements.len(),
                false,
                writer,
            );
            self.write_expr(expr, names, surface, writer);
            writer.newline();
        }
    }

    /// Emit a statement run, re-sugaring authored destructuring expansions
    /// back to their pattern declaration.
    ///
    /// Only intact ID runs recorded in presentation are folded; the first statement owns
    /// leading trivia for the recovered declaration. Other statements retain order and use
    /// `write_stmt`, except runtime-provided locals, which are omitted with their trivia.
    /// Empty input writes nothing. The return value says whether the final emitted sibling was
    /// a block statement, allowing a tail value to receive the required separator after it. Direct
    /// `write_stmt` calls do not perform either destructuring recovery or runtime-local suppression.
    pub(super) fn write_stmts(
        &self,
        stmts: &[HirStatement],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let mut index = 0;
        let mut wrote_any = false;
        let mut previous_was_block = false;
        let mut previous_compact_if = false;
        while index < stmts.len() {
            let stmt = &stmts[index];
            if let Some(subject) = self.yield_await_run(&stmts[index..]) {
                let separate = wrote_any && previous_was_block;
                if separate {
                    writer.newline();
                } else {
                    self.write_authored_blank_line(stmt.id, wrote_any, writer);
                }
                self.write_statement_trivia_at_boundary(
                    stmt.id,
                    separate || !wrote_any,
                    false,
                    writer,
                );
                writer.write(surface.keyword(TokenKind::Cede));
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                writer.write(" ");
                self.write_expr_prec(subject, 13, names, surface, writer);
                writer.newline();
                wrote_any = true;
                previous_was_block = false;
                previous_compact_if = false;
                index += 2;
                continue;
            }
            if let Some((binding, subject)) = self.destructure_run(&stmts[index..]) {
                let separate = wrote_any && previous_was_block;
                if separate {
                    writer.newline();
                } else {
                    self.write_authored_blank_line(stmt.id, wrote_any, writer);
                }
                self.write_statement_trivia_at_boundary(
                    stmt.id,
                    separate || !wrote_any,
                    false,
                    writer,
                );
                wrote_any = true;
                previous_was_block = false;
                previous_compact_if = false;
                writer.write(destructure_keyword(binding, surface));
                writer.write(" ");
                self.write_destructure_pattern(&binding.pattern, surface, writer);
                writer.write(" ← ");
                if binding.is_await {
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                    writer.write(" ");
                }
                if binding.is_await {
                    self.write_expr_prec(subject, 13, names, surface, writer);
                } else {
                    self.write_expr(subject, names, surface, writer);
                }
                writer.newline();
                index += binding.stmt_ids.len();
                continue;
            }
            index += 1;
            // Omit compiler-synthesized locals (shader implicit IO, CLI args);
            // they are runtime-provided, not authored source.
            if let HirStatementKind::Local(local) = &stmt.kind
                && local.runtime_provided
            {
                continue;
            }
            let is_block = Self::is_block_statement(stmt);
            let compact_if = self.is_compact_if(stmt);
            let separate = wrote_any
                && (previous_was_block || is_block)
                && !(previous_compact_if && compact_if);
            if separate {
                writer.newline();
            } else {
                self.write_authored_blank_line(stmt.id, wrote_any, writer);
            }
            self.write_statement_trivia_at_boundary(
                stmt.id,
                separate || !wrote_any,
                is_block && !(wrote_any && previous_compact_if && compact_if),
                writer,
            );
            wrote_any = true;
            previous_was_block = is_block;
            previous_compact_if = compact_if;
            self.write_stmt_without_trivia(stmt, names, surface, writer);
        }
        previous_was_block
    }

    /// Reconstruct only an intact, witnessed yield-await expansion.
    fn yield_await_run<'s>(&self, stmts: &'s [HirStatement]) -> Option<&'s HirExpression> {
        let [first, second, ..] = stmts else {
            return None;
        };
        let HirStatementKind::Local(local) = &first.kind else {
            return None;
        };
        if !local.is_await
            || local.await_store.is_some()
            || !self
                .presentation
                .decls
                .has_flag(local.def_id, DefWitnessFlags::YIELD_AWAIT)
            || self.presentation.trivia.for_hir(second.id).is_some()
        {
            return None;
        }
        let HirStatementKind::Expr(expr) = &second.kind else {
            return None;
        };
        let HirExpressionKind::Yield(value) = &expr.kind else {
            return None;
        };
        if !matches!(value.kind, HirExpressionKind::Path(id) if id == local.def_id) {
            return None;
        }
        local.init.as_ref()
    }

    /// A simple single-arm check can group with another such check, even when
    /// its one statement is emitted in braces rather than on the condition line.
    fn is_compact_if(&self, stmt: &HirStatement) -> bool {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            return false;
        };
        let HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: None,
            ..
        } = &expr.kind
        else {
            return false;
        };
        if self.presentation.trivia.block_has_trivia(then_block) {
            return false;
        }
        match (then_block.statements.as_slice(), then_block.expr.as_deref()) {
            ([statement], None) => !Self::is_block_statement(statement),
            ([], Some(expr)) => !matches!(
                expr.kind,
                HirExpressionKind::If { .. }
                    | HirExpressionKind::Block(_)
                    | HirExpressionKind::Match { .. }
                    | HirExpressionKind::PolicyDispatch { .. }
                    | HirExpressionKind::Loop(_)
                    | HirExpressionKind::While(..)
                    | HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::Handled { .. }
            ),
            _ => false,
        }
    }

    /// Whether an authored statement emits a block-form control construct rather than a value.
    /// Value-position conditionals and matches live under `Local` and therefore never enter
    /// this probe; only standalone effect statements receive the forced separators.
    fn is_block_statement(stmt: &HirStatement) -> bool {
        match &stmt.kind {
            HirStatementKind::Guard(_) => true,
            HirStatementKind::Expr(expr) => matches!(
                &expr.kind,
                HirExpressionKind::Block(_)
                    | HirExpressionKind::If { .. }
                    | HirExpressionKind::Match { .. }
                    | HirExpressionKind::PolicyDispatch { .. }
                    | HirExpressionKind::Loop(_)
                    | HirExpressionKind::While(..)
                    | HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::Handled { .. }
            ),
            _ => false,
        }
    }

    /// Emit a branch-link comment before its `elif` / `else` keyword.
    /// Only parser-owned continuation trivia is considered here.
    fn write_continuation_trivia(&self, block: &HirBlock, writer: &mut CodeWriter) {
        let owner = block
            .expr
            .as_ref()
            .map(|expr| expr.id)
            .or_else(|| block.statements.first().map(|stmt| stmt.id));
        if let Some(owner) = owner
            && self.presentation.trivia.for_continuation(owner).is_some()
        {
            writer.newline();
            self.write_hir_continuation_trivia(owner, writer);
        }
    }

    /// Emit a link comment run without choosing the preceding line boundary.
    pub(super) fn write_hir_continuation_trivia(&self, id: HirId, writer: &mut CodeWriter) -> bool {
        let Some(trivia) = self.presentation.trivia.for_continuation(id) else {
            return false;
        };
        self.write_trivia_at_boundary(trivia, true, true, writer);
        true
    }

    /// Emit a catch-link comment run; the caller has already ended the protected block line.
    pub(super) fn write_cape_continuation_trivia(
        &self,
        catch: &radix_hir::HirCatch,
        writer: &mut CodeWriter,
    ) -> bool {
        let Some(trivia) = self
            .presentation
            .trivia
            .for_continuation_def(catch.binding_def_id)
        else {
            return false;
        };
        self.write_trivia_at_boundary(trivia, true, true, writer);
        true
    }

    /// Write one statement's trivia after placing the boundary separator.
    fn write_statement_trivia_at_boundary(
        &self,
        id: HirId,
        trim_leading: bool,
        trim_trailing: bool,
        writer: &mut CodeWriter,
    ) {
        if let Some(trivia) = self.presentation.trivia.for_hir(id) {
            self.write_trivia_at_boundary(trivia, trim_leading, trim_trailing, writer);
        }
    }

    /// Clip boundary newlines from one trivia run and write its comments.
    fn write_trivia_at_boundary(
        &self,
        trivia: &[radix_hir::HirTrivia],
        trim_leading: bool,
        trim_trailing: bool,
        writer: &mut CodeWriter,
    ) {
        let start = if trim_leading {
            trivia
                .iter()
                .position(|item| matches!(item, radix_hir::HirTrivia::CommentLine { .. }))
                .unwrap_or(trivia.len())
        } else {
            0
        };
        let end = if trim_trailing {
            trivia
                .iter()
                .rposition(|item| matches!(item, radix_hir::HirTrivia::CommentLine { .. }))
                .map_or(start, |last| last + 1)
        } else {
            trivia.len()
        };
        if start < end {
            crate::trivia::write_leading_trivia(&trivia[start..end], self.interner, writer);
        }
    }

    /// Keep the blank line the author left before a statement (or tail expression).
    ///
    /// Writes one empty line when the node's leading run is newline-only with a blank
    /// line in it, however many the author wrote. A comment-bearing run is skipped:
    /// `write_leading_trivia` owns its blank lines. Nothing is written before the first
    /// node of a block (`follows_node` false), so no blank line follows an opening brace
    /// or begins the program; the closing brace never gets one because block-end runs
    /// have no blank-line slot.
    fn write_authored_blank_line(&self, id: HirId, follows_node: bool, writer: &mut CodeWriter) {
        if follows_node
            && self.presentation.trivia.for_hir(id).is_none()
            && self.presentation.trivia.has_blank_line_before(id)
        {
            writer.newline();
        }
    }

    /// The authored destructuring binding whose lowered run starts `stmts`,
    /// with the subject expression the pattern reads. `None` when the run is
    /// not intact or no subject can be recovered (emission then falls back to expanded
    /// statements). Requires a nonempty recorded `stmt_ids` list, as installed by `module`.
    /// Exact ID order is checked across the whole run; only the first statement's expression
    /// shape is inspected. Other field/binding consistency is trusted from the witness.
    /// A hoisted run uses the first local's initializer directly; an unhoisted local unwraps
    /// its place projection, while an unhoisted expression statement is itself the subject.
    pub(super) fn destructure_run<'s>(
        &'s self,
        stmts: &'s [HirStatement],
    ) -> Option<(&'s radix_hir::HirDestructureBinding, &'s HirExpression)> {
        let first = stmts.first()?;
        let binding = self.presentation.bindings.destructures.get(&first.id)?;
        let run = stmts.get(..binding.stmt_ids.len())?;
        if !run
            .iter()
            .zip(&binding.stmt_ids)
            .all(|(stmt, id)| stmt.id == *id)
        {
            return None;
        }
        let subject = match &first.kind {
            HirStatementKind::Local(local) if binding.hoisted => local.init.as_ref()?,
            HirStatementKind::Local(local) => destructure_place(local.init.as_ref()?)?,
            HirStatementKind::Expr(expr) if !binding.hoisted => expr,
            _ => return None,
        };
        Some((binding, subject))
    }

    /// Append an authored array/object destructuring pattern with localized alias/rest words.
    ///
    /// Element/field order is retained; absent array elements become `_`, absent aliases keep
    /// the original field name, and an absent rest adds nothing. Empty collections still
    /// write their delimiters. Symbols must belong to this generator's interner.
    pub(super) fn write_destructure_pattern(
        &self,
        pattern: &radix_hir::HirDestructurePattern,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let (open, close, mut items, rest) = match pattern {
            radix_hir::HirDestructurePattern::Array { elements, rest } => (
                "[",
                "]",
                elements
                    .iter()
                    .map(|element| {
                        element.map_or_else(|| "?".to_owned(), |name| self.symbol_to_string(name))
                    })
                    .collect::<Vec<_>>(),
                rest,
            ),
            radix_hir::HirDestructurePattern::Object { fields, rest } => (
                "{",
                "}",
                fields
                    .iter()
                    .map(|(name, alias)| match alias {
                        Some(alias) => format!(
                            "{} {} {}",
                            self.symbol_to_string(*name),
                            surface.keyword(TokenKind::Ut),
                            self.symbol_to_string(*alias)
                        ),
                        None => self.symbol_to_string(*name),
                    })
                    .collect::<Vec<_>>(),
                rest,
            ),
        };
        if let Some(rest) = rest {
            items.push(format!(
                "{} {}",
                surface.keyword(TokenKind::Ceteri),
                self.symbol_to_string(*rest)
            ));
        }
        writer.write(open);
        writer.write(&items.join(", "));
        writer.write(close);
    }

    /// Emit one statement's normalized source without its leading presentation trivia.
    ///
    /// `write_stmts` owns the boundary-aware trivia pass. Focused emitter fixtures may call this
    /// primitive directly when no presentation attachment is needed.
    pub(super) fn write_stmt_without_trivia(
        &self,
        stmt: &HirStatement,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                self.write_local_stmt(local, names, surface, writer);
            }
            HirStatementKind::Expr(expr) => {
                // Authored discard binding (`sit T ? ← expr` or `sit T ? ↢ future`):
                // lowering drops the declaration, so presentation facts restore it.
                if let Some(discard) = self.presentation.bindings.discards.get(&expr.id) {
                    let keyword = match (discard.is_await(), discard.mutable) {
                        (true, false) => surface.contextual_keyword(radix_lexer::KeywordId::Sit),
                        (true, true) => surface.contextual_keyword(radix_lexer::KeywordId::Varia),
                        (false, false) if discard.ty.is_some() => {
                            surface.contextual_keyword(radix_lexer::KeywordId::Sit)
                        }
                        (false, false) => surface.contextual_keyword(radix_lexer::KeywordId::Fixum),
                        (false, true) => surface.contextual_keyword(radix_lexer::KeywordId::Varia),
                    };
                    writer.write(keyword);
                    writer.write(" ");
                    if let Some(ty) = discard.ty {
                        let site = HirTypeSite {
                            owner: HirOwnerRef::Hir(expr.id),
                            slot: HirTypeSlot::DiscardBinding,
                        };
                        let rendered = self.render_type_at(&site, ty, names, surface);
                        writer.write(&rendered);
                        writer.write(" ");
                    }
                    let rhs = match (&expr.kind, discard.is_await()) {
                        (HirExpressionKind::Await(inner), true) => inner.as_ref(),
                        _ => expr,
                    };
                    if discard.await_form == radix_hir::HirDiscardAwait::Arrow {
                        writer.write("? ← ");
                        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                        writer.write(" ");
                        self.write_expr_prec(rhs, 13, names, surface, writer);
                    } else {
                        writer.write(if discard.is_await() {
                            "? ↢ "
                        } else {
                            "? ← "
                        });
                        self.write_expr(rhs, names, surface, writer);
                    }
                    writer.newline();
                    return;
                }
                self.write_expr(expr, names, surface, writer);
                writer.newline();
            }
            HirStatementKind::Return(value) => {
                if let Some(HirExpression {
                    kind: HirExpressionKind::ReturnAwait(future),
                    ..
                }) = value
                {
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
                    writer.write(" ");
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                    writer.write(" ");
                    self.write_expr_prec(future, 13, names, surface, writer);
                    writer.newline();
                    return;
                }
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
                if let Some(expr) = value {
                    writer.write(" ");
                    self.write_expr(expr, names, surface, writer);
                }
                writer.newline();
            }
            HirStatementKind::ReturnThread(value) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Filum));
                if let Some(expr) = value {
                    writer.write(" ");
                    self.write_expr(expr, names, surface, writer);
                }
                writer.newline();
            }
            HirStatementKind::ReduceNext(value) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
                writer.write(" ");
                self.write_expr(value, names, surface, writer);
                writer.newline();
            }
            HirStatementKind::UnsupportedReduceStop => {
                self.record_type_emission_error(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirFaber"),
                );
            }
            HirStatementKind::ReduceStop => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Siste));
            }
            HirStatementKind::Break => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Rumpe));
            }
            HirStatementKind::Continue => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Perge));
            }
            HirStatementKind::Pass => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Tacet));
            }
            HirStatementKind::IncDec(inc_dec) => {
                self.write_expr(&inc_dec.target, names, surface, writer);
                writer.write(match inc_dec.op {
                    radix_hir::HirIncDecOp::Inc => " ↑",
                    radix_hir::HirIncDecOp::Dec => " ↓",
                });
                writer.newline();
            }
            HirStatementKind::Guard(custodi) => {
                writer.write(surface.keyword(TokenKind::Custodi));
                writer.writeln(" {");
                writer.indented(|writer| {
                    for clause in &custodi.clauses {
                        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Si));
                        writer.write(" ");
                        self.write_expr(&clause.cond, names, surface, writer);
                        writer.writeln(" {");
                        writer.indented(|writer| {
                            self.write_block(&clause.body, names, surface, writer);
                            self.write_block_end_trivia(&clause.body, writer);
                        });
                        writer.writeln("}");
                    }
                });
                writer.writeln("}");
            }
        }
    }

    /// Return the raw regex pattern when an inferred non-null regex initializes
    /// an optional regex binding. Re-emitting the concrete `regex` word would
    /// infer the initializer as optional too, changing the HIR value type.
    fn inferred_optional_regex_literal(
        &self,
        local: &HirLocal,
        init: &HirExpression,
    ) -> Option<Symbol> {
        let slot = local.ty?;
        let Type::Option(inner) = self.types.get(slot) else {
            return None;
        };
        if !matches!(self.types.get(*inner), Type::Primitive(Primitive::Regex))
            || init.ty != Some(*inner)
        {
            return None;
        }
        let HirExpressionKind::Literal(HirLiteral::Regex(pattern, _)) = &init.kind else {
            return None;
        };
        Some(*pattern)
    }

    /// Emit a local declaration using semantic facts plus authored type/assignment witnesses.
    ///
    /// Size declarations have their own head and assignment glyph. Ordinary declarations
    /// distinguish compile-time, runtime, awaited, and reference bindings; no semantic type
    /// falls back to an authored type form or `_`. An absent initializer writes no assignment.
    /// Exclusive access markers may move from the type spelling to the value side, while
    /// conversion-assignment initializers omit the synthetic repeated binding target.
    fn write_local_stmt(
        &self,
        local: &HirLocal,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if local.size.is_decl() {
            // `let size H ← h` / static `const size N = 3` (la `magnitudo`):
            // the declaration spelling is the whole statement — no type
            // annotation, no generic params; the glyph law picks `=` for the
            // compile-time natural and `←` for the runtime lift.
            writer.write(surface.contextual_keyword(if local.size.is_static() {
                radix_lexer::KeywordId::Fixum
            } else {
                radix_lexer::KeywordId::Sit
            }));
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Magnitudo));
            writer.write(" ");
            writer.write(&self.symbol_to_string(local.name));
            if let Some(init) = &local.init {
                if local.size.is_static() {
                    writer.write(" = ");
                } else {
                    writer.write(" ← ");
                }
                self.write_expr(init, names, surface, writer);
            }
            writer.newline();
            return;
        }
        let await_assignment = self
            .presentation
            .decls
            .has_flag(local.def_id, DefWitnessFlags::AWAIT_ASSIGNMENT);
        // `fixum` states a compile-time fact (`=`); a run-time read-only name
        // is `sit`. A `ref` view of a writable-name cell leads with the mode
        // word the type renders, with no `varia`.
        let compile_time = self
            .presentation
            .decls
            .has_flag(local.def_id, DefWitnessFlags::COMPILE_TIME_LOCAL);
        let site = HirTypeSite {
            owner: HirOwnerRef::Def(local.def_id),
            slot: HirTypeSlot::Declared,
        };
        let ref_prefix = format!("{} ", surface.keyword(TokenKind::De));
        let ref_local = local.mutable
            && !local.is_await
            && !await_assignment
            && local.init.is_some()
            && local.ty.is_some_and(|ty| {
                self.render_type_at(&site, ty, names, surface)
                    .starts_with(&ref_prefix)
            });
        let keyword = match (local.is_await, local.mutable) {
            (_, false) if !compile_time => surface.contextual_keyword(radix_lexer::KeywordId::Sit),
            (_, false) => surface.contextual_keyword(radix_lexer::KeywordId::Fixum),
            (false, true) if ref_local => "",
            (_, true) => surface.contextual_keyword(radix_lexer::KeywordId::Varia),
        };
        if !keyword.is_empty() {
            writer.write(keyword);
            writer.write(" ");
        }
        let mut value_marker: Option<&str> = None;
        if let Some(ty) = local.ty {
            // The authored form at this site is the sole authority for
            // concrete versus hole spelling. An absent site falls back to
            // the canonical concrete type in `type_to_faber_at`. An
            // initializer-free authored hole re-emits as `_`: a bare hole
            // binding with a later assignment type-checks, so materializing
            // the inferred type would change the authored surface and fail
            // output re-validation.
            let mut rendered = self.render_type_at(&site, ty, names, surface);
            // Exclusive `copy`/`own` bindings put the mode on the value side:
            // keeping it on both the type and initializer would duplicate the marker.
            // Conversion assignment owns its own value spelling and is excluded.
            if local.init.as_ref().is_some_and(|init| {
                !matches!(
                    init.kind,
                    HirExpressionKind::ConversionAssign { .. }
                        | HirExpressionKind::ShapedConversionAssign(_)
                )
            }) && let Some(marker) = self.exclusive_binding_marker(ty)
            {
                let word = surface.keyword(marker);
                if let Some(rest) = rendered.strip_prefix(&format!("{word} ")) {
                    rendered = rest.to_owned();
                    value_marker = Some(word);
                }
            }
            // Every declaration writes its type slot: an inferred local
            // re-emits as `let _ name ← e`.
            writer.write(&rendered);
            writer.write(" ");
        } else {
            // A pre-finalization or hand-built local may not have a semantic
            // `ty` field yet. A present form still owns its authored spelling;
            // use its witness for the same site-aware render path.
            let rendered = match self
                .presentation
                .authored_type_forms
                .get(&site)
                .map(|form| form.ty)
            {
                Some(form_ty) => self.render_type_at(&site, form_ty, names, surface),
                None => "_".to_owned(),
            };
            writer.write(&rendered);
            writer.write(" ");
        }
        writer.write(&self.symbol_to_string(local.name));
        if let Some(init) = &local.init {
            if let HirExpressionKind::ShapedConversionAssign(assignment) = &init.kind {
                self.write_shaped_assignment_tail(assignment, names, surface, writer);
            } else if let HirExpressionKind::ConversionAssign {
                source,
                recovery,
                params,
                ..
            } = &init.kind
            {
                // Typed `↤` initializer: lowering stores the binding as the
                // assignment target, so re-emit as
                // `binding ↤ source [⊥ default]` — never `binding ← binding
                // ↤ source`.
                writer.write(" ↤ ");
                self.write_expr_prec(source, 1, names, surface, writer);
                self.write_conversion_assign_via(params, surface, writer);
                if let Some(recovery) = recovery {
                    writer.write(" ⊥ ");
                    self.write_expr_prec(recovery, 12, names, surface, writer);
                }
            } else {
                let arrow_await = local.is_await && !await_assignment && value_marker.is_none();
                let glyph = if compile_time {
                    " = "
                } else if await_assignment || (local.is_await && !arrow_await) {
                    " ↢ "
                } else {
                    " ← "
                };
                writer.write(glyph);
                if arrow_await {
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                    writer.write(" ");
                }
                if let Some(word) = value_marker {
                    writer.write(word);
                    writer.write(" ");
                }
                if let Some(pattern) = self.inferred_optional_regex_literal(local, init) {
                    self.write_inferred_regex_literal(pattern, writer);
                } else if arrow_await {
                    self.write_expr_prec(init, 13, names, surface, writer);
                } else {
                    self.write_expr(init, names, surface, writer);
                }
            }
        }
        writer.newline();
    }
}

/// Borrow the declaration keyword selected by a destructuring witness's await/mutable flags.
///
/// No type or compile-time posture is inferred here. All four flag combinations have a
/// spelling; `surface` owns localization and the returned borrow. This writes no text.
pub(super) fn destructure_keyword<'s>(
    binding: &radix_hir::HirDestructureBinding,
    surface: &'s impl KeywordSurface,
) -> &'s str {
    if binding.mutable {
        surface.contextual_keyword(radix_lexer::KeywordId::Varia)
    } else {
        surface.contextual_keyword(radix_lexer::KeywordId::Sit)
    }
}

/// Recover the place subject from the first expanded local of an un-hoisted
/// destructuring run: the receiver of its index, field, or `omissa` read, or
/// the whole initializer for a whole-value rest.
///
/// Tuple expansions use their first element's index receiver; empty tuples or a different
/// first-element shape return `None`. Method names and remaining tuple elements are not
/// checked, so this is valid only for the lowered destructuring shapes supplied by callers.
fn destructure_place(init: &HirExpression) -> Option<&HirExpression> {
    match &init.kind {
        HirExpressionKind::Index(subject, _)
        | HirExpressionKind::Field(subject, _)
        | HirExpressionKind::MethodCall(subject, ..) => Some(subject),
        HirExpressionKind::Tuple(elements, _) => match &elements.first()?.kind {
            HirExpressionKind::Index(subject, _) => Some(subject),
            _ => None,
        },
        _ => Some(init),
    }
}

#[cfg(test)]
#[path = "stmt_test.rs"]
mod tests;
