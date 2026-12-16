//! Control-flow, block, handler, closure, and statement-like expression emission.
//!
//! Covers `Block`, `Si`, `Handled`, `Trap`, `CallDefault`, `Discerne`, `Clausura`,
//! `Scribe`, `Adfirma`, `Ad`, and fail-closed legacy `Cede` rejection.

use super::EmitEnv;
use crate::state::ExprWitnessFlags;
use crate::stmt::CompactBlockMode;
use crate::surface::KeywordSurface;
use radix_codegen_shared::{CodeWriter, CodegenError, FormatStyle};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBlock, HirCatch, HirExpression, HirExpressionKind, HirId, HirMatchArm, HirOwnerRef,
    HirParam, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Symbol, TokenKind};
use radix_types::{Type, TypeId};

/// Borrowed payload of a `Si` conditional expression.
#[derive(Clone, Copy)]
pub(super) struct SiSpec<'a> {
    pub(super) expr_id: HirId,
    pub(super) cond: &'a HirExpression,
    pub(super) then_block: &'a HirBlock,
    pub(super) then_catch: Option<&'a HirCatch>,
    pub(super) else_block: Option<&'a HirBlock>,
}

/// Borrowed payload of a `Clausura` closure expression.
#[derive(Clone, Copy)]
pub(super) struct ClausuraSpec<'a> {
    pub(super) expr: &'a HirExpression,
    pub(super) params: &'a [HirParam],
    pub(super) ret: Option<TypeId>,
    pub(super) err: Option<TypeId>,
    pub(super) body: &'a HirExpression,
}

impl crate::FaberCodegen<'_> {
    /// Whether `block` is the synthetic unbraced `pass` (`tacet`) unit value literal.
    ///
    /// Authored brace blocks always populate `block.end` via `Lowerer::lower_block`, so an
    /// unbreakable, trivia-free `[Pass]` block with `end.is_none()` and `expr.is_none()`
    /// uniquely identifies the value-position `pass` literal while preserving FHIR compatibility.
    #[must_use]
    pub(crate) fn is_unit_pass_literal(&self, block: &HirBlock) -> bool {
        block.breakable.is_none()
            && block.end.is_none()
            && block.expr.is_none()
            && block.discipline == Default::default()
            && matches!(
                block.statements.as_slice(),
                [radix_hir::HirStatement {
                    id,
                    kind: radix_hir::HirStatementKind::Pass,
                    ..
                }] if self.presentation.trivia.for_hir(*id).is_none()
            )
    }

    /// Emit a block expression, preserving `fac [modifier]` on breakable scopes.
    pub(super) fn write_block_expr<S: KeywordSurface>(
        &self,
        block: &HirBlock,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if self.is_unit_pass_literal(block) {
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Tacet),
            );
            return;
        }
        // A plain `fac { }` body is a breakable scope: `rumpe` exits
        // the block, not the enclosing loop. Dropping the keyword
        // would change what `rumpe`/`perge` target.
        if block.breakable.is_some() {
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Fac));
            self.write_fac_modifiers(block, env.surface, writer);
            writer.write(" ");
        }
        self.write_braced_block_from(block, 0, true, false, env.names, env.surface, writer);
    }

    /// Emit a `Si` expression, re-sugaring guard statements and ballot checks first.
    pub(super) fn write_si_expr<S: KeywordSurface>(
        &self,
        spec: SiSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if spec.then_catch.is_none() {
            if spec.else_block.is_none()
                && self
                    .presentation
                    .expr_surface
                    .has_flag(spec.expr_id, ExprWitnessFlags::GUARD_SI)
                && self.write_guard_stmt(spec.cond, spec.then_block, env.names, env.surface, writer)
            {
                return;
            }
            if self.write_check_ballot(
                spec.cond,
                spec.then_block,
                spec.else_block,
                env.names,
                env.surface,
                writer,
            ) {
                return;
            }
        }
        self.write_si_chain(
            spec.cond,
            spec.then_block,
            spec.then_catch,
            spec.else_block,
            env.names,
            env.surface,
            writer,
        );
    }

    /// Emit a `capta { ... }` capture boundary expression.
    pub(super) fn write_trap_expr<S: KeywordSurface>(
        &self,
        body: &HirBlock,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(env.surface.keyword(TokenKind::Capta));
        self.write_braced_block_from(body, 0, true, true, env.names, env.surface, writer);
    }

    /// Emit a fallible call default `call ⊥ default`.
    pub(super) fn write_call_default_expr<S: KeywordSurface>(
        &self,
        body: &HirBlock,
        default: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some(call) = body.expr.as_deref() {
            self.write_expr_prec_env(call, 13, env, writer);
        }
        writer.write(" ⊥ ");
        self.write_expr_prec_env(default, 11, env, writer);
    }

    /// Emit a `discerne` / `elige` match expression.
    pub(super) fn write_discerne_expr<S: KeywordSurface>(
        &self,
        expr_id: HirId,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        exhaustive: bool,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let authored_elige = !exhaustive
            && scrutinees.len() == 1
            && self
                .presentation
                .expr_surface
                .has_flag(expr_id, ExprWitnessFlags::ELIGE_EXPR);
        let authored_default = authored_elige
            || self
                .presentation
                .expr_surface
                .has_flag(expr_id, ExprWitnessFlags::MATCH_DEFAULT);
        writer.write(if authored_elige {
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Elige)
        } else {
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Discerne)
        });
        if exhaustive {
            writer.write(" ");
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Omnia),
            );
        }
        writer.write(" ");
        for (idx, scrutinee) in scrutinees.iter().enumerate() {
            if idx > 0 {
                writer.write(" ");
                writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Cum));
                writer.write(" ");
            }
            self.write_expr_env(scrutinee, env, writer);
        }
        writer.writeln(" {");
        writer.indented(|writer| {
            self.write_match_arms(
                arms,
                authored_elige,
                authored_default,
                env.names,
                env.surface,
                writer,
            );
        });
        writer.write("}");
    }

    /// Emit a compile-time `discerne P { casu a { ... } ceterum { ... } }` policy dispatch.
    pub(super) fn write_policy_dispatch_expr<S: KeywordSurface>(
        &self,
        param: Symbol,
        arms: &[radix_hir::HirPolicyDispatchArm],
        exhaustive: bool,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Discerne),
        );
        if exhaustive {
            writer.write(" ");
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Omnia),
            );
        }
        writer.write(" ");
        writer.write(&self.symbol_to_string(param));
        writer.writeln(" {");
        writer.indented(|writer| {
            for arm in arms {
                if arm.is_default {
                    writer.write(
                        env.surface
                            .contextual_keyword(radix_lexer::KeywordId::Ceterum),
                    );
                } else {
                    writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Casu));
                    writer.write(" ");
                    self.write_policy_pattern(&arm.pattern, env.surface, writer);
                }
                let compact_mode = match self.format_style {
                    FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
                    FormatStyle::Common => Some(CompactBlockMode::ThenOnly),
                    FormatStyle::Preserve | FormatStyle::Canonical => None,
                };
                if let Some(mode) = compact_mode
                    && let HirExpressionKind::Block(block) = &arm.body.kind
                    && self.try_write_compact_block_body(
                        block,
                        false,
                        mode,
                        env.names,
                        env.surface,
                        writer,
                    )
                {
                    writer.newline();
                    continue;
                }
                if let HirExpressionKind::Block(block) = &arm.body.kind {
                    self.write_braced_block_from(
                        block,
                        0,
                        true,
                        true,
                        env.names,
                        env.surface,
                        writer,
                    );
                    writer.newline();
                    continue;
                }
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_match_arm_body(&arm.body, env.names, env.surface, writer);
                });
                writer.writeln("}");
            }
        });
        writer.write("}");
    }

    fn write_policy_pattern<S: KeywordSurface>(
        &self,
        pattern: &radix_hir::HirPolicyPattern,
        surface: &S,
        writer: &mut CodeWriter,
    ) {
        match pattern {
            radix_hir::HirPolicyPattern::Member(member) => {
                writer.write(&self.symbol_to_string(*member));
            }
            radix_hir::HirPolicyPattern::Wildcard => writer.write("_"),
            radix_hir::HirPolicyPattern::Or(alternatives) => {
                for (index, alternative) in alternatives.iter().enumerate() {
                    if index > 0 {
                        writer.write(" ");
                        writer.write(surface.keyword(TokenKind::Aut));
                        writer.write(" ");
                    }
                    self.write_policy_pattern(alternative, surface, writer);
                }
            }
        }
    }

    /// Emit a compile-time `P ≡ a` / `P ≢ a` policy predicate.
    pub(super) fn write_policy_test_expr(
        &self,
        param: Symbol,
        member: Symbol,
        negated: bool,
        writer: &mut CodeWriter,
    ) {
        writer.write(&self.symbol_to_string(param));
        writer.write(if negated { " ≢ " } else { " ≡ " });
        writer.write(&self.symbol_to_string(member));
    }

    /// Reconstruct a handled body while retaining its grammar-level attachment.
    pub(super) fn write_handled_expr<S: KeywordSurface>(
        &self,
        body: &HirBlock,
        catch: &HirCatch,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        // Attached handlers (`elige … cape`, `itera … cape`):
        // the handled body's tail is the construct itself.
        if body.statements.is_empty()
            && let Some(expr) = &body.expr
            && self.accepts_attached_cape(expr)
        {
            self.write_expr_env(expr, env, writer);
            self.write_cape_clause(catch, false, env, writer);
            return;
        }
        self.write_handled_fac_block(body, catch, env, writer);
    }

    /// Emit `fac [modifier] { body } cape err { ... }`.
    fn write_handled_fac_block<S: KeywordSurface>(
        &self,
        body: &HirBlock,
        catch: &HirCatch,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let inner = if body.statements.is_empty() {
            match body.expr.as_deref().map(|expr| &expr.kind) {
                Some(HirExpressionKind::Block(inner)) => Some(inner),
                _ => None,
            }
        } else {
            None
        };
        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Fac));
        if let Some(inner) = inner {
            self.write_fac_modifiers(inner, env.surface, writer);
        }
        let effective = inner.unwrap_or(body);
        self.write_braced_block_with_end_trivia(
            effective,
            0,
            true,
            true,
            body,
            env.names,
            env.surface,
            writer,
        );
        self.write_cape_clause(catch, true, env, writer);
    }

    /// Emit the separator, optional continuation trivia, and `cape binding { ... }` clause.
    fn write_cape_clause<S: KeywordSurface>(
        &self,
        catch: &HirCatch,
        newline_before_cape: bool,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let has_trivia = self
            .presentation
            .trivia
            .for_continuation_def(catch.binding_def_id)
            .is_some();
        if newline_before_cape {
            writer.newline();
            if has_trivia {
                writer.newline();
                self.write_cape_continuation_trivia(catch, writer);
            }
        } else if has_trivia {
            writer.newline();
            writer.newline();
            self.write_cape_continuation_trivia(catch, writer);
        } else {
            writer.write(" ");
        }
        writer.write(env.surface.keyword(TokenKind::Cape));
        writer.write(" ");
        self.write_cape_block_named(
            &catch.body,
            Some(catch.binding_name),
            env.names,
            env.surface,
            writer,
        );
    }

    /// Whether the rendered form accepts an attached handler without a `fac` wrapper.
    fn accepts_attached_cape(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Match { .. } => self
                .presentation
                .expr_surface
                .has_flag(expr.id, ExprWitnessFlags::ELIGE_EXPR),
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::ForLockstep { .. } => true,
            _ => false,
        }
    }

    /// Whether a closure expression prints with an open `∴` / `ergo` tail rather than braces.
    pub(crate) fn closure_has_open_tail(&self, expr_id: HirId, body: &HirExpression) -> bool {
        if self.format_style.is_canonical() {
            return false;
        }
        match &body.kind {
            HirExpressionKind::Block(block) => {
                if self.is_unit_pass_literal(block) {
                    return true;
                }
                match self.format_style {
                    FormatStyle::Canonical => false,
                    FormatStyle::Preserve => {
                        self.presentation
                            .expr_surface
                            .has_flag(expr_id, ExprWitnessFlags::CLOSURE_THEN)
                            && !self.is_compact_empty_block(block, 0, true)
                    }
                    FormatStyle::Compact => {
                        (self
                            .presentation
                            .expr_surface
                            .has_flag(expr_id, ExprWitnessFlags::CLOSURE_THEN)
                            && !self.is_compact_empty_block(block, 0, true))
                            || (block.breakable.is_none()
                                && !self.presentation.trivia.block_has_trivia(block)
                                && block.expr.is_none()
                                && block.statements.len() == 1
                                && self.is_compact_then_stmt(&block.statements[0]))
                    }
                    FormatStyle::Common => {
                        block.breakable.is_none() && self.block_has_compact_therefore_return(block)
                    }
                }
            }
            HirExpressionKind::Handled { .. } => false,
            _ => true,
        }
    }

    /// Emit a closure expression in lexical-block or compact `∴` form.
    pub(super) fn write_clausura_expr<S: KeywordSurface>(
        &self,
        spec: ClausuraSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(env.surface.keyword(TokenKind::Functio));
        writer.write(" ");
        self.write_clausura_params(spec.params, env, writer);
        let (is_readonly, is_capturing, is_pure, is_static) =
            spec.expr.ty.map_or((false, false, false, false), |ty| {
                match self.types.get(ty) {
                    Type::Func(sig) => (
                        sig.is_readonly,
                        sig.is_capturing,
                        sig.is_pure,
                        sig.is_static,
                    ),
                    _ => (false, false, false, false),
                }
            });
        self.write_callable_purity_modifiers(
            is_readonly,
            is_capturing,
            is_pure,
            is_static,
            env.surface,
            writer,
        );
        if let Some(ret) = spec.ret {
            writer.write(" → ");
            let site = HirTypeSite {
                owner: HirOwnerRef::Hir(spec.expr.id),
                slot: HirTypeSlot::Return,
            };
            let rendered = self.render_type_at(&site, ret, env.names, env.surface);
            writer.write(&rendered);
        }
        if let Some(err) = spec.err {
            writer.write(" ⇥ ");
            let site = HirTypeSite {
                owner: HirOwnerRef::Hir(spec.expr.id),
                slot: HirTypeSlot::Error,
            };
            let rendered = self.render_type_at(&site, err, env.names, env.surface);
            writer.write(&rendered);
        }
        let closure_compact_mode = match self.format_style {
            FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
            FormatStyle::Common => Some(CompactBlockMode::ThereforeOnly),
            FormatStyle::Preserve | FormatStyle::Canonical => None,
        };
        match &spec.body.kind {
            HirExpressionKind::Block(block)
                if matches!(
                    self.format_style,
                    FormatStyle::Preserve | FormatStyle::Compact
                ) && self
                    .presentation
                    .expr_surface
                    .has_flag(spec.expr.id, ExprWitnessFlags::CLOSURE_THEN)
                    && !self.is_compact_empty_block(block, 0, true) =>
            {
                writer.write(" ");
                writer.write(env.surface.keyword(TokenKind::Ergo));
                if block
                    .statements
                    .first()
                    .is_some_and(|stmt| self.presentation.trivia.for_hir(stmt.id).is_some())
                {
                    writer.newline();
                } else {
                    writer.write(" ");
                }
                let start = writer.as_str().len();
                self.write_stmts(&block.statements, env.names, env.surface, writer);
                if writer.as_str().len() > start {
                    writer.strip_final_newline();
                }
            }
            HirExpressionKind::Block(block)
                if !self.is_unit_pass_literal(block)
                    && let Some(mode) = closure_compact_mode
                    && block.breakable.is_none()
                    && self.try_write_compact_block_body(
                        block,
                        false,
                        mode,
                        env.names,
                        env.surface,
                        writer,
                    ) => {}
            HirExpressionKind::Block(block)
                if !self.is_unit_pass_literal(block) && block.breakable.is_none() =>
            {
                writer.write(" ");
                self.write_expr_env(spec.body, env, writer);
            }
            HirExpressionKind::Block(block) if !self.is_unit_pass_literal(block) => {
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_expr_env(spec.body, env, writer);
                    writer.writeln("");
                });
                writer.write("}");
            }
            HirExpressionKind::Handled { .. } => {
                writer.writeln(" {");
                writer.indented(|writer| {
                    self.write_expr_env(spec.body, env, writer);
                    writer.writeln("");
                });
                writer.write("}");
            }
            _ if self.format_style.is_canonical() => {
                writer.writeln(" {");
                writer.indented(|writer| {
                    writer.write(env.surface.keyword(TokenKind::Redde));
                    writer.write(" ");
                    self.write_expr_env(spec.body, env, writer);
                    writer.newline();
                });
                writer.write("}");
            }
            _ => {
                writer.write(" ∴ ");
                self.write_expr_env(spec.body, env, writer);
            }
        }
    }

    /// Emit the required parenthesized closure parameter signature.
    fn write_clausura_params<S: KeywordSurface>(
        &self,
        params: &[HirParam],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let rendered_params: Vec<String> = params
            .iter()
            .enumerate()
            .map(|(idx, param)| {
                let site = HirTypeSite {
                    owner: HirOwnerRef::Def(param.def_id),
                    slot: HirTypeSlot::ClosureParameter(
                        self.slot_ordinal(idx, "closure parameter count"),
                    ),
                };
                self.render_type_at(&site, param.ty, env.names, env.surface)
            })
            .collect();
        writer.write("(");
        for (idx, (param, rendered)) in params.iter().zip(&rendered_params).enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(rendered);
            writer.write(" ");
            writer.write(&self.symbol_to_string(param.name));
            self.write_sponte_marker(param.sponte, env.surface, writer);
            if let Some(default) = &param.default {
                writer.write(" ");
                writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Vel));
                writer.write(" ");
                self.write_expr_env(default, env, writer);
            }
        }
        writer.write(")");
    }

    /// Emit an assertion `adfirma cond [mori message]`.
    pub(super) fn write_adfirma_expr<S: KeywordSurface>(
        &self,
        cond: &HirExpression,
        message: Option<&HirExpression>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(env.surface.keyword(TokenKind::Adfirma));
        writer.write(" ");
        self.write_expr_env(cond, env, writer);
        if let Some(message) = message {
            // The message particle is `mori` (`panic`), not `secus`.
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Mori));
            writer.write(" ");
            self.write_expr_env(message, env, writer);
        }
    }

    /// Emit a route/dispatch `ad 'route' [(opener)]` or `aperi 'route' [(opener)]` expression.
    pub(super) fn write_ad_expr<S: KeywordSurface>(
        &self,
        is_open: bool,
        route: Symbol,
        opener: Option<&HirExpression>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let keyword = if is_open {
            radix_lexer::KeywordId::Aperi
        } else {
            radix_lexer::KeywordId::Ad
        };
        writer.write(env.surface.contextual_keyword(keyword));
        writer.write(" '");
        writer.write(self.interner.resolve(route));
        writer.write("'");
        if let Some(opener) = opener {
            writer.write(" (");
            self.write_expr_env(opener, env, writer);
            writer.write(")");
        }
    }

    /// Fail closed when a legacy context-dependent `Cede` reaches expression emission.
    pub(super) fn write_legacy_cede_error(&self, writer: &mut CodeWriter) {
        let placeholder = self.record_type_emission_error(CodegenError {
            message: "cannot emit legacy context-dependent cede HIR".into(),
            args: vec![DiagnosticArg::new(
                "issue",
                "legacy_cede_reached_faber_codegen",
            )],
        });
        writer.write(&placeholder);
    }
}
