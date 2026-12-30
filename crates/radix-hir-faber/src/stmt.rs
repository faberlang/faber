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
use radix_codegen_shared::{CodeWriter, FormatStyle};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirLocal, HirOwnerRef, HirStatement, HirStatementKind, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::{Primitive, Type};
use unicode_width::UnicodeWidthStr;

/// Structural emptiness of a statement block slice for `Canonical`, `Compact`, and `Common` formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EmptyBlockShape {
    /// No rendered statements, no included tail expression, and no inner/continuation trivia.
    Empty,
    /// Solely one `tacet`/`pass` statement, no included tail expression, and no trivia.
    PassOnly,
    /// Rendered statements, an included tail expression, or attached trivia.
    NonEmpty,
}

/// Which inline compact body spellings a call site permits when collapsing a single-item block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompactBlockMode {
    /// Prefer `∴ expr` for single valued returns, else `ergo`/`then <stmt>` for other single statements.
    ThereforeOrThen,
    /// Allow `∴ expr` for single valued returns only; never emit `ergo`/`then <stmt>`.
    ThereforeOnly,
    /// Emit `ergo`/`then <stmt>` for eligible single statements (including `then return expr`); never emit `∴`.
    ThenOnly,
}

impl super::FaberCodegen<'_> {
    /// Emit an authored fac header's runtime marker followed by its disciplines.
    pub(super) fn write_fac_modifiers(
        &self,
        block: &HirBlock,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(kind) = block
            .breakable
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
    ///
    /// When the block already rendered statements, one blank line separates
    /// prior code from the trailing comment; an empty comment-only block gets
    /// no leading blank line. Trailing blank lines before `}` are always trimmed.
    pub(super) fn write_block_end_trivia(&self, block: &HirBlock, writer: &mut CodeWriter) {
        if let Some(end) = &block.end
            && let Some(trivia) = self.presentation.trivia.for_anchor(&end.id)
        {
            if !writer.as_str().ends_with("{\n") && !writer.as_str().is_empty() {
                writer.newline();
            }
            self.write_trivia_at_boundary(trivia, true, true, writer);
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
        // In `Common`, multi-branch `if`/`elif`/`else` chains stay braced on every arm;
        // only standalone `if` guards (no `else`/`elif` and no `catch`) collapse to `then <stmt>`.
        let allow_chain_compact = !self.format_style.is_common();
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Si));
        writer.write(" ");
        self.write_expr(cond, names, surface, writer);
        self.write_si_branch_body(
            Some(cond),
            then_block,
            catch.is_none() && (else_block.is_none() || allow_chain_compact),
            names,
            surface,
            writer,
        );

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
                self.write_si_branch_body(
                    Some(sin_cond),
                    sin_then,
                    sin_catch.is_none() && allow_chain_compact,
                    names,
                    surface,
                    writer,
                );
                if let Some(sin_catch) = sin_catch {
                    self.write_arm_cape(sin_catch, names, surface, writer);
                }
                next_else = sin_else;
            } else if let Some((body, else_catch)) = self.as_secus_arm_catch(block) {
                // The handled body is the authored arm block itself; bracing
                // it keeps the handler attached to the `secus` arm instead of
                // compacting the synthetic tail into `ergo redde fac …`.
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Secus));
                self.write_braced_block_from(body, 0, true, true, names, surface, writer);
                self.write_arm_cape(else_catch, names, surface, writer);
                break;
            } else {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Secus));
                self.write_si_branch_body(None, block, allow_chain_compact, names, surface, writer);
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

    /// Append a branch preserving authored `ergo <stmt>` single-line form vs braced `{ ... }`.
    ///
    /// Authored brace blocks carry `block.end.is_some()` and stay braced in `Preserve`;
    /// `Canonical` always braces; `Compact` collapses eligible single-return (`∴`) and
    /// single-statement (`ergo`) blocks without trivia; `Common` collapses eligible standalone
    /// `if` guards to keyword `ergo`/`then <stmt>` (never `∴`) while bracing multi-branch chains.
    /// `Common` further restricts that inline form to simple-condition control-flow exits that
    /// fit the optional wrap width.
    pub(super) fn write_si_branch_body(
        &self,
        cond: Option<&HirExpression>,
        block: &HirBlock,
        allow_compact: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let mode = match self.format_style {
            FormatStyle::Preserve if block.end.is_none() => Some(CompactBlockMode::ThenOnly),
            FormatStyle::Preserve | FormatStyle::Canonical => None,
            FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
            FormatStyle::Common => Some(CompactBlockMode::ThenOnly),
        };
        if allow_compact
            && let Some(mode) = mode
            && self.try_write_if_then_body(
                cond,
                block,
                block.end.is_none(),
                mode,
                names,
                surface,
                writer,
            )
        {
            return;
        }

        self.write_braced_block_from(block, 0, true, true, names, surface, writer);
    }

    /// Emit a compact `if`/`guard` body, applying `Common` inline-`if` restrictions.
    #[allow(clippy::too_many_arguments)]
    fn try_write_if_then_body(
        &self,
        cond: Option<&HirExpression>,
        block: &HirBlock,
        allow_tail_return: bool,
        mode: CompactBlockMode,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        if self.format_style.is_common() && !self.common_if_may_inline(cond, block) {
            return false;
        }
        let mark = writer.mark();
        let start = writer.as_str().len();
        if !self.try_write_compact_block_body(
            block,
            allow_tail_return,
            mode,
            names,
            surface,
            writer,
        ) {
            return false;
        }
        if self.format_style.is_common()
            && (writer.as_str()[start..].contains('\n')
                || self.common_inline_line_exceeds_format_width(writer))
        {
            writer.rewind(mark);
            return false;
        }
        true
    }

    /// Whether `Common` may emit `if <cond> then <stmt>` on one line.
    ///
    /// Inline form is reserved for a simple condition (no `and`/`or`) and a
    /// pure control-flow exit (`return`, `throw`, `break`, `continue`).
    fn common_if_may_inline(&self, cond: Option<&HirExpression>, block: &HirBlock) -> bool {
        let Some(cond) = cond else {
            return false;
        };
        if cond_has_compound_and_or(cond) {
            return false;
        }
        if let Some(tail) = block.expr.as_deref() {
            return block.statements.is_empty() && self.is_compact_then_expr(tail);
        }
        block.statements.len() == 1 && is_common_inline_if_exit_stmt(&block.statements[0])
    }

    /// Whether the current writer line exceeds the existing wrap width.
    ///
    /// Unset width means wrapping is off, so no width-based brace applies.
    fn common_inline_line_exceeds_format_width(&self, writer: &CodeWriter) -> bool {
        let Some(width) = self.format_width else {
            return false;
        };
        let line = writer.as_str().rsplit('\n').next().unwrap_or("");
        UnicodeWidthStr::width(line) > width
    }

    /// Authored statements in `block` from `start` onward, excluding runtime-provided locals.
    fn authored_block_stmts(block: &HirBlock, start: usize) -> impl Iterator<Item = &HirStatement> {
        block.statements[start..].iter().filter(
            |stmt| !matches!(&stmt.kind, HirStatementKind::Local(local) if local.runtime_provided),
        )
    }

    /// Whether `block` from `start` onward carries block-end, statement, tail, or continuation trivia.
    fn block_slice_has_trivia(
        &self,
        block: &HirBlock,
        start: usize,
        include_tail_expr: bool,
    ) -> bool {
        if let Some(end) = &block.end
            && self.presentation.trivia.for_anchor(&end.id).is_some()
        {
            return true;
        }
        Self::authored_block_stmts(block, start).any(|stmt| {
            self.presentation.trivia.for_hir(stmt.id).is_some()
                || self.presentation.trivia.for_continuation(stmt.id).is_some()
        }) || (include_tail_expr
            && block.expr.as_ref().is_some_and(|expr| {
                self.presentation.trivia.for_hir(expr.id).is_some()
                    || self.presentation.trivia.for_continuation(expr.id).is_some()
            }))
    }

    /// Classify a statement block slice for empty-block formatting under `Canonical` / `Compact`.
    pub(super) fn empty_block_shape(
        &self,
        block: &HirBlock,
        start: usize,
        include_tail_expr: bool,
    ) -> EmptyBlockShape {
        if include_tail_expr && block.expr.is_some() {
            return EmptyBlockShape::NonEmpty;
        }
        if self.block_slice_has_trivia(block, start, include_tail_expr) {
            return EmptyBlockShape::NonEmpty;
        }
        let mut authored = Self::authored_block_stmts(block, start);
        match authored.next() {
            None => EmptyBlockShape::Empty,
            Some(first)
                if authored.next().is_none() && matches!(first.kind, HirStatementKind::Pass) =>
            {
                EmptyBlockShape::PassOnly
            }
            Some(_) => EmptyBlockShape::NonEmpty,
        }
    }

    /// Whether `block` collapses to `{}` on the same line under `Compact` or `Common`.
    pub(super) fn is_compact_empty_block(
        &self,
        block: &HirBlock,
        start: usize,
        include_tail_expr: bool,
    ) -> bool {
        matches!(
            self.format_style,
            FormatStyle::Compact | FormatStyle::Common
        ) && matches!(
            self.empty_block_shape(block, start, include_tail_expr),
            EmptyBlockShape::Empty | EmptyBlockShape::PassOnly
        )
    }

    /// Write a braced statement block `{ ... }` without a trailing newline, applying
    /// `Canonical` empty-block `pass`/`tacet` insertion and `Compact` `{}` collapse.
    ///
    /// When `leading_space` is `true`, writes a single space before `{`. `start` skips
    /// prefix statements already represented in an enclosing head (loop binders, catch
    /// bindings). `include_tail_expr` is `false` only for explicit `incipit` blocks whose
    /// tail expression prints in the `exitus` header clause.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_braced_block_from(
        &self,
        block: &HirBlock,
        start: usize,
        include_tail_expr: bool,
        leading_space: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_braced_block_with_end_trivia(
            block,
            start,
            include_tail_expr,
            leading_space,
            block,
            names,
            surface,
            writer,
        );
    }

    /// Write a braced statement block using `end_trivia_block` as the owner of block-end
    /// trivia (needed when a handled `fac` body unwraps a sole inner block).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_braced_block_with_end_trivia(
        &self,
        block: &HirBlock,
        start: usize,
        include_tail_expr: bool,
        leading_space: bool,
        end_trivia_block: &HirBlock,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let extra_end_trivia = end_trivia_block
            .end
            .as_ref()
            .is_some_and(|end| self.presentation.trivia.for_anchor(&end.id).is_some());
        let shape = if extra_end_trivia {
            EmptyBlockShape::NonEmpty
        } else {
            self.empty_block_shape(block, start, include_tail_expr)
        };
        if leading_space {
            writer.write(" ");
        }
        if matches!(
            self.format_style,
            FormatStyle::Compact | FormatStyle::Common
        ) && matches!(shape, EmptyBlockShape::Empty | EmptyBlockShape::PassOnly)
        {
            writer.write("{}");
            return;
        }
        writer.writeln("{");
        writer.indented(|writer| {
            if self.format_style.is_canonical() && shape == EmptyBlockShape::Empty {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Tacet));
                return;
            }
            if include_tail_expr {
                self.write_block_from(block, start, names, surface, writer);
            } else {
                self.write_stmts(&block.statements[start..], names, surface, writer);
            }
            self.write_block_end_trivia(end_trivia_block, writer);
        });
        writer.write("}");
    }

    /// Whether `block` is a trivia-free single valued return eligible for `∴ <expr>`.
    pub(super) fn block_has_compact_therefore_return(&self, block: &HirBlock) -> bool {
        !self.presentation.trivia.block_has_trivia(block)
            && block.expr.is_none()
            && block.statements.len() == 1
            && matches!(
                &block.statements[0].kind,
                HirStatementKind::Return(Some(expr)) if self.is_compact_therefore_expr(expr)
            )
    }

    /// Emit a single-return (` ∴ <expr>`) or single-statement (` ergo <stmt>`) body without a
    /// trailing newline when `block` carries no trivia and fits the requested compact mode.
    ///
    /// `allow_tail_return` permits a statement-free tail expression (`block.expr`) to print as a
    /// compact return (safe only when the block was authored as an `ergo` tail, never for a braced
    /// value-producing block).
    pub(super) fn try_write_compact_block_body(
        &self,
        block: &HirBlock,
        allow_tail_return: bool,
        mode: CompactBlockMode,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        if self.presentation.trivia.block_has_trivia(block) {
            return false;
        }
        let allow_therefore = matches!(
            mode,
            CompactBlockMode::ThereforeOrThen | CompactBlockMode::ThereforeOnly
        );
        let allow_then = matches!(
            mode,
            CompactBlockMode::ThereforeOrThen | CompactBlockMode::ThenOnly
        );
        if block.expr.is_none() && block.statements.len() == 1 {
            if allow_therefore
                && let HirStatementKind::Return(Some(expr)) = &block.statements[0].kind
                && self.is_compact_therefore_expr(expr)
            {
                writer.write(" ∴ ");
                self.write_expr(expr, names, surface, writer);
                return true;
            }
            if allow_then && self.is_compact_then_stmt(&block.statements[0]) {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ergo));
                writer.write(" ");
                let start = writer.as_str().len();
                self.write_stmt_without_trivia(&block.statements[0], names, surface, writer);
                if writer.as_str().len() > start {
                    writer.strip_final_newline();
                }
                return true;
            }
        }
        if allow_tail_return
            && block.statements.is_empty()
            && let Some(tail) = block.expr.as_deref()
        {
            if allow_therefore && self.is_compact_therefore_expr(tail) {
                writer.write(" ∴ ");
                self.write_expr(tail, names, surface, writer);
                return true;
            }
            if allow_then {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ergo));
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Redde));
                writer.write(" ");
                self.write_expr(tail, names, surface, writer);
                return true;
            }
        }
        false
    }

    /// Whether `expr` can stand cleanly after a compact `∴` joint without multi-line block
    /// ambiguity or statement-only `exspecta` return syntax.
    pub(super) fn is_compact_therefore_expr(&self, expr: &HirExpression) -> bool {
        !matches!(expr.kind, HirExpressionKind::ReturnAwait(_)) && self.is_compact_then_expr(expr)
    }

    /// Whether a single statement in an authored `ergo` (`then`) branch is safe to keep inline
    /// without braces or dangling-else / multi-line block ambiguity.
    pub(super) fn is_compact_then_stmt(&self, stmt: &HirStatement) -> bool {
        match &stmt.kind {
            HirStatementKind::Return(_)
            | HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::IncDec(_) => true,
            HirStatementKind::Pass => !matches!(
                self.format_style,
                FormatStyle::Compact | FormatStyle::Common
            ),
            HirStatementKind::Expr(expr) => {
                !self.presentation.bindings.discards.contains_key(&expr.id)
                    && self.is_compact_then_expr(expr)
            }
            HirStatementKind::Local(_)
            | HirStatementKind::Guard(_)
            | HirStatementKind::UnsupportedReduceStop => false,
        }
    }

    fn is_compact_then_expr(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Block(block) => self.is_unit_pass_literal(block),
            HirExpressionKind::If { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::CarriedReduction { .. }
            | HirExpressionKind::Reduction { .. } => false,
            _ => true,
        }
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
            self.write_braced_block_from(
                block,
                usize::from(skip_binding_local),
                true,
                true,
                names,
                surface,
                writer,
            );
            return;
        }

        writer.write("_");
        self.write_braced_block_from(block, 0, true, true, names, surface, writer);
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
        self.write_block_from_inner(block, 0, false, names, surface, writer);
    }

    /// Emit an implicit top-level entry block, optionally allowing a file-header
    /// comment block at `file_start` to keep its authored trailing blank line.
    pub(super) fn write_block_with_file_start(
        &self,
        block: &HirBlock,
        file_start: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_block_from_inner(block, 0, file_start, names, surface, writer);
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
        self.write_block_from_inner(block, start, false, names, surface, writer);
    }

    fn write_block_from_inner(
        &self,
        block: &HirBlock,
        start: usize,
        file_start: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let wrote_stmts = self.write_stmts_inner(
            &block.statements[start..],
            file_start,
            names,
            surface,
            writer,
        );
        if let Some(expr) = &block.expr {
            self.write_stmt_separator_and_trivia(
                expr.id,
                wrote_stmts,
                file_start && !wrote_stmts,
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
    /// Empty input writes nothing. Returns whether any statement rendered. Direct
    /// `write_stmt` calls do not perform either destructuring recovery or runtime-local suppression.
    pub(super) fn write_stmts(
        &self,
        stmts: &[HirStatement],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        self.write_stmts_inner(stmts, false, names, surface, writer)
    }

    fn write_stmts_inner(
        &self,
        stmts: &[HirStatement],
        file_start: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) -> bool {
        let mut index = 0;
        let mut wrote_any = false;
        while index < stmts.len() {
            let stmt = &stmts[index];
            if let Some(subject) = self.yield_await_run(&stmts[index..]) {
                self.write_stmt_separator_and_trivia(
                    stmt.id,
                    wrote_any,
                    file_start && !wrote_any,
                    writer,
                );
                writer.write(surface.keyword(TokenKind::Cede));
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Exspecta));
                writer.write(" ");
                self.write_expr_prec(subject, 13, names, surface, writer);
                writer.newline();
                wrote_any = true;
                index += 2;
                continue;
            }
            if let Some((binding, subject)) = self.destructure_run(&stmts[index..]) {
                self.write_stmt_separator_and_trivia(
                    stmt.id,
                    wrote_any,
                    file_start && !wrote_any,
                    writer,
                );
                wrote_any = true;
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
            self.write_stmt_separator_and_trivia(
                stmt.id,
                wrote_any,
                file_start && !wrote_any,
                writer,
            );
            wrote_any = true;
            self.write_stmt_without_trivia(stmt, names, surface, writer);
        }
        wrote_any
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

    /// Emit the canonical separator and leading trivia before one statement or tail expression.
    ///
    /// Statements stay tight unless the author left a blank line (capped at one) or the
    /// statement carries a leading comment after prior code (which always gets one blank line
    /// above it). Comments stay attached to the statement below them unless `allow_trailing_blank`
    /// is set for a file-header comment at the very start of an implicit-entry file.
    fn write_stmt_separator_and_trivia(
        &self,
        id: HirId,
        follows_code: bool,
        allow_trailing_blank: bool,
        writer: &mut CodeWriter,
    ) {
        if let Some(trivia) = self.presentation.trivia.for_hir(id) {
            if follows_code {
                writer.newline();
            }
            self.write_trivia_at_boundary(trivia, true, !allow_trailing_blank, writer);
        } else if follows_code && self.presentation.trivia.has_blank_line_before(id) {
            writer.newline();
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
        let trimmed = crate::trivia::trim_boundary_newlines(trivia, trim_leading, trim_trailing);
        if !trimmed.is_empty() {
            crate::trivia::write_leading_trivia(trimmed, self.interner, writer);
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
                    if (discard.await_form == radix_hir::HirDiscardAwait::Arrow
                        && !self.format_style.is_compact())
                        || (discard.is_await() && self.format_style.is_canonical())
                    {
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
                if matches!(
                    self.format_style,
                    FormatStyle::Compact | FormatStyle::Common
                ) && self.numeric_twin_call(expr).is_none()
                    && let Some((target, op)) = self.try_compact_inc_dec(expr)
                {
                    self.write_expr(target, names, surface, writer);
                    writer.write(match op {
                        radix_hir::HirIncDecOp::Inc => " ↑",
                        radix_hir::HirIncDecOp::Dec => " ↓",
                    });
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
                    radix_codegen_shared::carried_reduce_target_unsupported_named("faber"),
                );
            }
            HirStatementKind::ReduceStop => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Siste));
            }
            HirStatementKind::Break(None) => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Rumpe));
            }
            HirStatementKind::Break(Some(target)) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Rumpe));
                self.write_apud_coordinates(&target.coordinates, surface, writer);
                writer.newline();
            }
            HirStatementKind::Continue(None) => {
                writer.writeln(surface.contextual_keyword(radix_lexer::KeywordId::Perge));
            }
            HirStatementKind::Continue(Some(target)) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Perge));
                self.write_apud_coordinates(&target.coordinates, surface, writer);
                writer.newline();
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
                        let compact_mode = match self.format_style {
                            FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
                            FormatStyle::Common => Some(CompactBlockMode::ThenOnly),
                            FormatStyle::Preserve | FormatStyle::Canonical => None,
                        };
                        if let Some(mode) = compact_mode
                            && self.try_write_if_then_body(
                                Some(&clause.cond),
                                &clause.body,
                                false,
                                mode,
                                names,
                                surface,
                                writer,
                            )
                        {
                            writer.newline();
                            continue;
                        }
                        self.write_braced_block_from(
                            &clause.body,
                            0,
                            true,
                            true,
                            names,
                            surface,
                            writer,
                        );
                        writer.newline();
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
        let mut declared_is_concrete = false;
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
            declared_is_concrete = rendered != "_";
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
                self.write_conversion_assign_source(
                    source,
                    params,
                    recovery.is_some(),
                    names,
                    surface,
                    writer,
                );
                self.write_conversion_assign_via(params, surface, writer);
                if let Some(recovery) = recovery {
                    writer.write(" ⊥ ");
                    self.write_expr_prec(recovery, 11, names, surface, writer);
                }
            } else if !self.format_style.is_preserve()
                && !self.is_lane_protected(init.id)
                && declared_is_concrete
                && !compile_time
                && !local.is_await
                && value_marker.is_none()
                && let HirExpressionKind::Conversion {
                    implicit: None,
                    source,
                    target: radix_hir::HirConversionTarget::Type(conv_ty),
                    params,
                    recovery,
                    route: _,
                } = &init.kind
                && !self.is_direct_return_route_conversion(init.id, source, params)
                && local.ty.is_some_and(|lt| {
                    self.types
                        .equals(self.types.peel_access_marker(lt).1, *conv_ty)
                })
            {
                // Collapse redundant `sit T x ← e ↦ T` into `sit T x ↤ e`.
                writer.write(" ↤ ");
                self.write_conversion_assign_source(
                    source,
                    params,
                    recovery.is_some(),
                    names,
                    surface,
                    writer,
                );
                self.write_conversion_assign_via(params, surface, writer);
                if let Some(recovery) = recovery {
                    writer.write(" ⊥ ");
                    self.write_expr_prec(recovery, 11, names, surface, writer);
                }
            } else {
                let arrow_await = local.is_await
                    && !self.format_style.is_compact()
                    && (self.format_style.is_canonical() || !await_assignment)
                    && value_marker.is_none();
                let glyph = if compile_time {
                    " = "
                } else if !arrow_await && (await_assignment || local.is_await) {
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

    /// Detect a statement-level `x ← x + 1` or `x ← x - 1` on a simple pure integer place
    /// eligible for compact `x ↑` / `x ↓` syntax.
    fn try_compact_inc_dec<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(&'e HirExpression, radix_hir::HirIncDecOp)> {
        let HirExpressionKind::Assign(place, value) = &expr.kind else {
            return None;
        };
        if !is_simple_inc_dec_place(place)
            || !place.ty.is_some_and(|ty| self.is_inc_dec_int_type(ty))
        {
            return None;
        }
        let value = peel_implicit_int_wrappers(value);
        let HirExpressionKind::Binary(op, lhs, rhs) = &value.kind else {
            return None;
        };
        match op {
            radix_hir::HirBinOp::Add => {
                if (same_simple_place(place, peel_implicit_int_wrappers(lhs))
                    && is_int_literal_one(rhs))
                    || (same_simple_place(place, peel_implicit_int_wrappers(rhs))
                        && is_int_literal_one(lhs))
                {
                    Some((place, radix_hir::HirIncDecOp::Inc))
                } else {
                    None
                }
            }
            radix_hir::HirBinOp::Sub => {
                if same_simple_place(place, peel_implicit_int_wrappers(lhs))
                    && is_int_literal_one(rhs)
                {
                    Some((place, radix_hir::HirIncDecOp::Dec))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether `ty` is a non-decimal, non-ranged integer type accepted identically by `↑`/`↓`.
    fn is_inc_dec_int_type(&self, mut ty: radix_types::TypeId) -> bool {
        for _ in 0..16 {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. } => return true,
                Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => return true,
                _ => return false,
            }
        }
        false
    }
}

fn peel_implicit_int_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => expr = source,
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            _ => return expr,
        }
    }
}

fn is_simple_inc_dec_place(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => is_simple_inc_dec_place(base),
        _ => false,
    }
}

fn same_simple_place(a: &HirExpression, b: &HirExpression) -> bool {
    match (&a.kind, &b.kind) {
        (HirExpressionKind::Path(da), HirExpressionKind::Path(db)) => da == db,
        (HirExpressionKind::Field(ba, fa), HirExpressionKind::Field(bb, fb)) => {
            fa == fb && same_simple_place(ba, bb)
        }
        _ => false,
    }
}

fn is_int_literal_one(expr: &HirExpression) -> bool {
    matches!(
        peel_implicit_int_wrappers(expr).kind,
        HirExpressionKind::Literal(HirLiteral::Int(1))
    )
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

/// Whether `cond` contains a compound `and`/`or` boolean chain.
fn cond_has_compound_and_or(cond: &HirExpression) -> bool {
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.0 {
                return;
            }
            if matches!(
                &expr.kind,
                HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or, _, _)
            ) {
                self.0 = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_expr(cond);
    finder.0
}

/// Whether `stmt` is a pure control-flow exit allowed on a `Common` inline `if`.
fn is_common_inline_if_exit_stmt(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Return(_)
        | HirStatementKind::ReturnThread(_)
        | HirStatementKind::Break(_)
        | HirStatementKind::Continue(_) => true,
        HirStatementKind::Expr(expr) => matches!(expr.kind, HirExpressionKind::Throw(_)),
        HirStatementKind::Local(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop
        | HirStatementKind::Pass
        | HirStatementKind::IncDec(_)
        | HirStatementKind::Guard(_) => false,
    }
}

#[cfg(test)]
#[path = "stmt_test.rs"]
mod tests;
