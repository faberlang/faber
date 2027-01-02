//! Loop, iteration, range, and field-walk projection emission.
//!
//! Covers `Loop`, `Dum`, `Itera`, `IteraLockstep`, `IteraCampi`, `IteraRange`,
//! `Intervallum`, implied-range head clauses, `apud` coordinates, `filum` chains,
//! and span-keyed projection of checked field-walk facts onto authored bodies.

use super::EmitEnv;
use crate::surface::KeywordSurface;
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_stmt, walk_stmt_mut,
};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFieldStep, HirFilum, HirForMode, HirId,
    HirLocal, HirLoopGuard, HirLoopGuardPolarity, HirOwnerRef, HirRangeKind, HirStatement,
    HirStatementKind, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Span, Symbol, TokenKind};
use radix_types::TypeId;

struct LaneClause<'a> {
    expr: &'a HirExpression,
    thread: HirFilum,
    mutable: bool,
    body: &'a HirBlock,
    coordinates: &'a [(DefId, Symbol)],
    guard: Option<&'a HirLoopGuard>,
    filter: Option<&'a HirExpression>,
    kind: LaneClauseKind<'a>,
}

enum LaneClauseKind<'a> {
    Single {
        mode: HirForMode,
        source: &'a HirExpression,
        binder: (DefId, Symbol),
    },
    Lockstep {
        sources: &'a [HirExpression],
        binders: &'a [(DefId, Symbol)],
    },
}

/// Localized loop-binder keyword (`sit` / `varia`) for single-word binder slots.
pub(super) fn loop_binder_keyword(mutable: bool, surface: &impl KeywordSurface) -> &str {
    surface.contextual_keyword(if mutable {
        radix_lexer::KeywordId::Varia
    } else {
        radix_lexer::KeywordId::Sit
    })
}

/// Emit immutable or mutable loop-binder markers in the selected reader surface.
///
/// English composes mutability as `let mut`; Latin has the single `sit` / `varia`
/// marker pair. Other localized surfaces follow their `sit` and `varia` rows.
pub(super) fn write_loop_binder_marker(
    writer: &mut CodeWriter,
    mutable: bool,
    surface: &impl KeywordSurface,
) {
    if mutable {
        let immutable = surface.contextual_keyword(radix_lexer::KeywordId::Sit);
        if immutable != radix_lexer::KeywordId::Sit.canonical_key() {
            writer.write(immutable);
            writer.write(" ");
        }
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Varia));
    } else {
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Sit));
    }
}

/// Match an implied-start `Intervallum` node and borrow its `(kind, end, step)`.
pub(super) fn implied_range_parts(
    expr: &HirExpression,
) -> Option<(HirRangeKind, &HirExpression, Option<&HirExpression>)> {
    match &expr.kind {
        HirExpressionKind::Range {
            implied_start: true,
            descending: false,
            kind,
            end,
            step,
            ..
        } => Some((*kind, end.as_ref(), step.as_deref())),
        _ => None,
    }
}

impl crate::FaberCodegen<'_> {
    /// Recover only a witnessed head conversion, rejecting missing or stale witnesses.
    fn itera_conversion<'a>(
        &self,
        expr: &HirExpression,
        binder: DefId,
        name: Symbol,
        body: &'a HirBlock,
    ) -> Option<(&'a HirLocal, &'a HirExpression, usize)> {
        let witness = self
            .presentation
            .loops
            .converted_binders
            .get(&(expr.id, binder));
        let matches_binder = |stmt: &'a HirStatement| {
            let HirStatementKind::Local(local) = &stmt.kind else {
                return None;
            };
            let init = local.init.as_ref()?;
            let HirExpressionKind::Conversion {
                source,
                implicit: None,
                ..
            } = &init.kind
            else {
                return None;
            };
            matches!(source.kind, HirExpressionKind::Path(id) if id == binder)
                .then_some((local, init))
        };
        if let Some(stmt_id) = witness {
            if let Some((index, stmt)) = body
                .statements
                .iter()
                .enumerate()
                .find(|(_, stmt)| stmt.id == *stmt_id)
            {
                if let Some((local, init)) = matches_binder(stmt) {
                    return Some((local, init, index));
                }
            }
        } else if !self.is_synthetic_itera_binder(name)
            || !body
                .statements
                .iter()
                .any(|stmt| matches_binder(stmt).is_some())
        {
            return None;
        }
        self.record_type_emission_error(CodegenError {
            message: "loop binder conversion cannot be re-emitted faithfully".into(),
            args: vec![DiagnosticArg::new(
                "issue",
                "itera_conversion_witness_missing",
            )],
        });
        None
    }

    fn write_itera_binder<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        binder: DefId,
        name: Symbol,
        body: &HirBlock,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) -> Option<usize> {
        if let Some((local, init, index)) = self.itera_conversion(expr, binder, name, body) {
            writer.write(&self.symbol_to_string(local.name));
            writer.write(" ↦ ");
            if let HirExpressionKind::Conversion {
                target,
                params,
                recovery,
                ..
            } = &init.kind
            {
                self.write_conversion_target_tail(
                    init.id,
                    target,
                    params,
                    recovery.as_deref(),
                    env,
                    writer,
                );
            }
            Some(index)
        } else {
            self.write_binder_symbol(name, writer);
            None
        }
    }

    fn itera_series_skip(
        &self,
        expr: &HirExpression,
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
    ) -> usize {
        let mut start = 0;
        for (binder, name) in bindings {
            if let Some((_, _, index)) = self.itera_conversion(expr, *binder, *name, body) {
                if index != start {
                    self.record_type_emission_error(CodegenError::impossible(
                        "misplaced loop binder conversion",
                        vec![],
                    ));
                }
                start += 1;
            }
        }
        start
    }

    fn write_loop_guards<S: KeywordSurface>(
        &self,
        guard: Option<&HirLoopGuard>,
        filter: Option<&HirExpression>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some(guard) = guard {
            let keyword = match guard.polarity {
                HirLoopGuardPolarity::While => radix_lexer::KeywordId::Dum,
                HirLoopGuardPolarity::Until => radix_lexer::KeywordId::Donec,
            };
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(keyword));
            writer.write(" ");
            self.write_expr_env(&guard.cond, env, writer);
        }
        if let Some(filter) = filter {
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Si));
            writer.write(" ");
            self.write_expr_env(filter, env, writer);
        }
    }

    /// Emit an `Itera` expression, collapsing eligible `filum` chains into a comma head.
    pub(super) fn write_itera_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some(chain) = self.filum_comma_chain(expr) {
            self.write_filum_comma_chain_expr(&chain, env, writer);
            return;
        }
        self.write_single_itera_expr(expr, env, writer);
    }

    /// Emit a collapsed comma-head `itera ... filum lane let b0, b1 { ... }` loop.
    fn write_filum_comma_chain_expr<S: KeywordSurface>(
        &self,
        chain: &[LaneClause<'_>],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let (Some(first), Some(last)) = (chain.first(), chain.last()) else {
            return;
        };
        writer.write(env.surface.keyword(TokenKind::Itera));
        writer.write(" ");
        let mut chain_coords = Vec::new();
        for (index, clause) in chain.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            match clause.kind {
                LaneClauseKind::Single { mode, source, .. } => {
                    self.write_itera_clause_source(mode, source, env, writer);
                }
                LaneClauseKind::Lockstep { sources, .. } => {
                    self.write_lockstep_sources(sources, env, writer);
                }
            }
            chain_coords.extend_from_slice(clause.coordinates);
            if let Some(witness) = self.range_coord_for(clause.expr) {
                chain_coords.push((witness.local, witness.name));
            }
        }
        self.write_apud_coordinates(&chain_coords, env.surface, writer);
        self.write_thread_clause(Some(first.thread.mode), env.surface, writer);
        writer.write(" ");
        write_loop_binder_marker(writer, first.mutable, env.surface);
        writer.write(" ");
        for (index, clause) in chain.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            match clause.kind {
                LaneClauseKind::Single {
                    binder: (def, name),
                    ..
                } => {
                    self.write_itera_binder(clause.expr, def, name, clause.body, env, writer);
                }
                LaneClauseKind::Lockstep { binders, .. } => {
                    self.write_lockstep_binders(clause.expr, binders, clause.body, env, writer);
                }
            }
        }
        self.write_loop_guards(last.guard, last.filter, env, writer);
        let prefix = self.lane_clause_prefix(last).unwrap_or_else(|| {
            self.record_type_emission_error(CodegenError::impossible(
                "misplaced loop binder conversion",
                vec![],
            ));
            0
        });
        // `lane_clause` rejects synthetic un-converted binders, so a comma-chain
        // head can never own a destructuring run at the top of the loop body.
        self.write_braced_block_from(
            last.body,
            prefix,
            true,
            true,
            env.names,
            env.surface,
            writer,
        );
    }

    /// Emit a single-level `itera` expression with optional coordinates, thread clause, and binder.
    fn write_single_itera_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::For {
            mode,
            coordinates,
            filum: thread_clause,
            binding,
            binding_name,
            iter,
            guard,
            filter,
            body: block,
            mutable,
            ..
        } = &expr.kind
        else {
            return;
        };
        writer.write(env.surface.keyword(TokenKind::Itera));
        writer.write(" ");
        self.write_itera_clause_source(*mode, iter, env, writer);
        let range_witness = self.range_coord_for(expr);
        let range_skip = usize::from(range_witness.is_some());
        if let Some(witness) = range_witness {
            let mut combined = coordinates.clone();
            combined.push((witness.local, witness.name));
            self.write_apud_coordinates(&combined, env.surface, writer);
        } else {
            self.write_apud_coordinates_for(expr.id, coordinates, block, env.surface, writer);
        }
        self.write_thread_clause(thread_clause.map(|f| f.mode), env.surface, writer);
        // A destructuring binder lowers to a synthetic element local
        // plus a leading run of pattern locals; re-sugar that run only when
        // the binder is synthetic and the run reads that element directly.
        let pattern = self
            .is_synthetic_itera_binder(*binding_name)
            .then(|| self.destructure_run(&block.statements[range_skip..]))
            .flatten()
            .filter(|(_, subject)| {
                matches!(subject.kind, HirExpressionKind::Path(def_id) if def_id == *binding)
            });
        let mut start = range_skip + pattern.map_or(0, |(binding, _)| binding.stmt_ids.len());
        let has_conversion = self
            .presentation
            .loops
            .converted_binders
            .contains_key(&(expr.id, *binding));
        if let Some((binding, _)) = pattern {
            writer.write(" ");
            write_loop_binder_marker(writer, *mutable, env.surface);
            writer.write(" ");
            self.write_destructure_pattern(&binding.pattern, env.surface, writer);
        } else if has_conversion || !self.is_synthetic_itera_binder(*binding_name) {
            writer.write(" ");
            write_loop_binder_marker(writer, *mutable, env.surface);
            writer.write(" ");
            if let Some(index) =
                self.write_itera_binder(expr, *binding, *binding_name, block, env, writer)
            {
                if index == start {
                    start += 1;
                } else {
                    self.record_type_emission_error(CodegenError::impossible(
                        "misplaced loop binder conversion",
                        vec![],
                    ));
                }
            }
        } else {
            self.itera_conversion(expr, *binding, *binding_name, block);
        }
        start += self.labeled_coord_skip(expr.id, block, start);
        self.write_loop_guards(guard.as_ref(), filter.as_deref(), env, writer);
        self.write_braced_block_from(block, start, true, true, env.names, env.surface, writer);
    }

    /// Emit a lockstep `itera ex s0 cum s1 [apud [c]] [let b0 cum b1] { ... }` loop.
    pub(super) fn write_itera_lockstep_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some(chain) = self.filum_comma_chain(expr) {
            self.write_filum_comma_chain_expr(&chain, env, writer);
            return;
        }
        let HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len: _,
            guard,
            filter,
            body,
            mutable,
            thread,
        } = &expr.kind
        else {
            return;
        };
        writer.write(env.surface.keyword(TokenKind::Itera));
        writer.write(" ");
        self.write_lockstep_sources(sources, env, writer);
        if let Some((_, coordinate_name)) = coordinates.first() {
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Apud));
            writer.write(" [");
            writer.write(&self.symbol_to_string(*coordinate_name));
            writer.write("]");
        }
        self.write_thread_clause(thread.map(|f| f.mode), env.surface, writer);
        if bindings.iter().any(|(binder, name)| {
            self.presentation
                .loops
                .converted_binders
                .contains_key(&(expr.id, *binder))
                || !self.is_synthetic_itera_binder(*name)
        }) {
            writer.write(" ");
            write_loop_binder_marker(writer, *mutable, env.surface);
            writer.write(" ");
            self.write_lockstep_binders(expr, bindings, body, env, writer);
        }
        let start = self.itera_series_skip(expr, bindings, body);
        self.write_loop_guards(guard.as_ref(), filter.as_deref(), env, writer);
        self.write_braced_block_from(body, start, true, true, env.names, env.surface, writer);
    }

    fn write_lockstep_sources<S: KeywordSurface>(
        &self,
        sources: &[HirExpression],
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let range_head = sources
            .first()
            .is_some_and(|source| matches!(source.kind, HirExpressionKind::Range { .. }));
        for (index, source) in sources.iter().enumerate() {
            if index > 0 {
                writer.write(" ");
                writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Cum));
                writer.write(" ");
                if let Some((kind, end, step)) = implied_range_parts(source) {
                    self.write_implied_range_clause(kind, end, step, 9, env, writer);
                    continue;
                }
                if matches!(
                    source.kind,
                    HirExpressionKind::Range {
                        descending: true,
                        ..
                    }
                ) {
                    writer.write(
                        env.surface
                            .contextual_keyword(radix_lexer::KeywordId::Retro),
                    );
                    writer.write(" ");
                }
                self.write_expr_env(source, env, writer);
            } else {
                self.write_itera_clause_source(
                    if range_head {
                        HirForMode::Range
                    } else {
                        HirForMode::From
                    },
                    source,
                    env,
                    writer,
                );
            }
        }
    }

    fn write_lockstep_binders<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let sep = format!(
            " {} ",
            env.surface.contextual_keyword(radix_lexer::KeywordId::Cum)
        );
        for (index, (binder, name)) in bindings.iter().enumerate() {
            if index > 0 {
                writer.write(&sep);
            }
            self.write_itera_binder(expr, *binder, *name, body, env, writer);
        }
    }

    /// Emit a field-walk `itera ex source apud [field_name] sit field_val { ... }` loop.
    pub(super) fn write_itera_campi_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::ForFields {
            source,
            name_binding_name,
            value_binding_name,
            guard,
            filter,
            authored_body,
            steps,
            ..
        } = &expr.kind
        else {
            return;
        };
        // Emit the full authored body with resolved types and canonical intrinsic
        // method names projected from the checked steps by span.
        let projected_body;
        let body = if steps.is_empty() {
            &**authored_body
        } else {
            projected_body = project_step_facts_onto_authored_body(authored_body, steps);
            &projected_body
        };
        writer.write(env.surface.keyword(TokenKind::Itera));
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Ex));
        writer.write(" ");
        self.write_expr_env(source, env, writer);
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Apud));
        writer.write(" [");
        writer.write(&self.symbol_to_string(*name_binding_name));
        writer.write("] ");
        write_loop_binder_marker(writer, false, env.surface);
        writer.write(" ");
        writer.write(&self.symbol_to_string(*value_binding_name));
        self.write_loop_guards(guard.as_ref(), filter.as_deref(), env, writer);
        self.write_braced_block_from(body, 0, true, true, env.names, env.surface, writer);
    }

    /// Emit a field map `mapa ex source sit binder { ... }` expression.
    ///
    /// The printed head and body are the authored ones.
    pub(super) fn write_mapa_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::MapFields {
            source,
            binder_name,
            additional,
            name_binding,
            coordinates,
            conversion,
            authored_body,
            ..
        } = &expr.kind
        else {
            return;
        };
        let body = &**authored_body;
        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Mapa));
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Ex));
        writer.write(" ");
        self.write_expr_env(source, env, writer);
        for (source, _, _) in additional {
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Et));
            writer.write(" ");
            self.write_expr_env(source, env, writer);
        }
        if let Some(first) = name_binding {
            let mut combined = Vec::with_capacity(1 + coordinates.len());
            combined.push(*first);
            combined.extend(coordinates.iter().copied());
            self.write_apud_coordinates_for(expr.id, &combined, body, env.surface, writer);
        }
        writer.write(" ");
        write_loop_binder_marker(writer, false, env.surface);
        writer.write(" ");
        writer.write(&self.symbol_to_string(*binder_name));
        for (_, _, name) in additional {
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Et));
            writer.write(" ");
            writer.write(&self.symbol_to_string(*name));
        }
        if let Some(ty) = conversion {
            let site = HirTypeSite {
                owner: HirOwnerRef::Hir(expr.id),
                slot: HirTypeSlot::ConversionTarget,
            };
            writer.write(" → ");
            writer.write(&self.render_type_at(&site, *ty, env.names, env.surface));
        }
        let body_start = self.labeled_coord_skip(expr.id, body, 0);
        self.write_braced_block_from(body, body_start, true, true, env.names, env.surface, writer);
    }

    /// Emit a legacy range-product `IteraRange` loop.
    pub(super) fn write_itera_range_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            mutable,
            ..
        } = &expr.kind
        else {
            return;
        };
        writer.write(env.surface.keyword(TokenKind::Itera));
        writer.write(" ");
        for (index, range) in ranges.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            self.write_itera_clause_source(HirForMode::Range, range, env, writer);
        }
        if bindings.iter().any(|(binder, name)| {
            self.presentation
                .loops
                .converted_binders
                .contains_key(&(expr.id, *binder))
                || !self.is_synthetic_itera_binder(*name)
        }) {
            writer.write(" ");
            write_loop_binder_marker(writer, *mutable, env.surface);
            writer.write(" ");
            // The product's binders are one same-clause series; `cum` keeps the
            // re-parsed head a single clause rather than a comma-separated
            // binder-group nest that no clause matches.
            let sep = format!(
                " {} ",
                env.surface.contextual_keyword(radix_lexer::KeywordId::Cum)
            );
            for (index, (binder, name)) in bindings.iter().enumerate() {
                if index > 0 {
                    writer.write(&sep);
                }
                self.write_itera_binder(expr, *binder, *name, body, env, writer);
            }
        }
        let start = self.itera_series_skip(expr, bindings, body);
        self.write_braced_block_from(body, start, true, true, env.names, env.surface, writer);
    }

    /// Emit an explicit range `start ‥/… end [per step]`.
    pub(super) fn write_intervallum_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &expr.kind
        else {
            return;
        };
        self.write_expr_prec_env(start, 9, env, writer);
        let glyph = match kind {
            HirRangeKind::Exclusive => "‥",
            HirRangeKind::Inclusive => "…",
        };
        writer.write(" ");
        writer.write(glyph);
        writer.write(" ");
        self.write_expr_prec_env(end, 9, env, writer);
        if let Some(step) = step {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Per));
            writer.write(" ");
            self.write_expr_prec_env(step, 9, env, writer);
        }
    }

    /// Emit a space axis domain, preserving authored zero-start range words.
    pub(crate) fn write_space_axis_domain<S: KeywordSurface>(
        &self,
        domain: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &S,
        writer: &mut CodeWriter,
    ) {
        if let Some((kind, end, step)) = implied_range_parts(domain) {
            let env = EmitEnv { names, surface };
            self.write_implied_range_clause(kind, end, step, 9, &env, writer);
        } else {
            self.write_expr(domain, names, surface, writer);
        }
    }

    /// Emit an implied-start range clause (`ante`/`usque end [per step]`) at `bound_prec`.
    pub(super) fn write_implied_range_clause<S: KeywordSurface>(
        &self,
        kind: HirRangeKind,
        end: &HirExpression,
        step: Option<&HirExpression>,
        bound_prec: u8,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if radix_hir::unbounded_range_direction(end)
            == Some(radix_hir::HirUnboundedRangeDirection::Ascending)
        {
            writer.write("∞");
        } else {
            writer.write(env.surface.contextual_keyword(match kind {
                HirRangeKind::Exclusive => radix_lexer::KeywordId::Ante,
                HirRangeKind::Inclusive => radix_lexer::KeywordId::Usque,
            }));
            writer.write(" ");
            self.write_expr_prec_env(end, bound_prec, env, writer);
        }
        if let Some(step) = step {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Per));
            writer.write(" ");
            self.write_expr_prec_env(step, bound_prec, env, writer);
        }
    }

    /// Emit a single binder symbol, printing `?` for a synthesized placeholder binder.
    pub(super) fn write_binder_symbol(&self, name: Symbol, writer: &mut CodeWriter) {
        if self.is_synthetic_itera_binder(name) {
            writer.write("?");
        } else {
            writer.write(&self.symbol_to_string(name));
        }
    }

    /// Emit a list of `(DefId, Symbol)` binders separated by `separator`.
    pub(super) fn write_separated_binders(
        &self,
        bindings: &[(DefId, Symbol)],
        separator: &str,
        writer: &mut CodeWriter,
    ) {
        for (index, (_, binding_name)) in bindings.iter().enumerate() {
            if index > 0 {
                writer.write(separator);
            }
            self.write_binder_symbol(*binding_name, writer);
        }
    }

    /// Emit a coordinate-binding clause in declaration order, restoring
    /// `label: pos` for live [`HirLabeledCoordinate`] witnesses owned by `expr_id`.
    pub(crate) fn write_apud_coordinates_for(
        &self,
        expr_id: HirId,
        coordinates: &[(DefId, Symbol)],
        body: &HirBlock,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_apud_coordinates_for_opt(expr_id, coordinates, Some(body), surface, writer);
    }

    /// Emit a coordinate-binding clause for a reduction (which may have no body
    /// block or may hold labeled axis bindings at head scope).
    pub(crate) fn write_apud_coordinates_for_opt(
        &self,
        expr_id: HirId,
        coordinates: &[(DefId, Symbol)],
        body: Option<&HirBlock>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if coordinates.is_empty() {
            return;
        }
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Apud));
        writer.write(" [");
        for (index, (pos_def, name)) in coordinates.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            if let Ok(slot) = u32::try_from(index)
                && let Some(witness) = self
                    .presentation
                    .loops
                    .labeled_coordinates
                    .get(&(expr_id, slot))
                && witness.position_local == *pos_def
                && match witness.stmt_id {
                    Some(stmt_id) => {
                        body.is_some_and(|b| b.statements.iter().any(|s| s.id == stmt_id))
                    }
                    None => true,
                }
            {
                writer.write(&self.symbol_to_string(witness.label));
                writer.write(": ");
            }
            writer.write(&self.symbol_to_string(*name));
        }
        writer.write("]");
    }

    /// Count leading synthesized labeled-coordinate prelude locals starting at `start`.
    fn labeled_coord_skip(&self, expr_id: HirId, body: &HirBlock, start: usize) -> usize {
        let mut skipped = 0;
        while let Some(stmt) = body.statements.get(start + skipped) {
            let is_labeled_prelude = self
                .presentation
                .loops
                .labeled_coordinates
                .values()
                .any(|w| w.expr == expr_id && w.stmt_id == Some(stmt.id));
            if is_labeled_prelude {
                skipped += 1;
            } else {
                break;
            }
        }
        skipped
    }

    /// Emit a coordinate-binding clause in declaration order, or nothing if empty.
    pub(crate) fn write_apud_coordinates(
        &self,
        coordinates: &[(DefId, Symbol)],
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if coordinates.is_empty() {
            return;
        }
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Apud));
        writer.write(" [");
        for (index, (_, name)) in coordinates.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(&self.symbol_to_string(*name));
        }
        writer.write("]");
    }

    /// Recognize the private element binding synthesized for a loop with no authored binder.
    pub(super) fn is_synthetic_itera_binder(&self, symbol: Symbol) -> bool {
        let name = self.interner.resolve(symbol);
        name.strip_prefix("__itera_element_").is_some_and(|suffix| {
            !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
        })
    }

    /// Return the materialized range `apud` witness for `expr` when its leading
    /// body statement still matches the recorded statement id.
    pub(super) fn range_coord_for(
        &self,
        expr: &HirExpression,
    ) -> Option<radix_hir::HirRangeCoordinate> {
        let witness = *self.presentation.loops.range_coordinates.get(&expr.id)?;
        let HirExpressionKind::For { body, .. } = &expr.kind else {
            return None;
        };
        let first = body.statements.first()?;
        (first.id == witness.stmt_id).then_some(witness)
    }

    fn lane_clause<'a>(&self, expr: &'a HirExpression) -> Option<LaneClause<'a>> {
        let printable = |def, name| {
            !self.is_synthetic_itera_binder(name)
                || self
                    .presentation
                    .loops
                    .converted_binders
                    .contains_key(&(expr.id, def))
        };
        let (thread, mutable, body, coordinates, guard, filter, kind) = match &expr.kind {
            HirExpressionKind::For {
                filum: Some(thread),
                mutable,
                binding,
                binding_name,
                body,
                coordinates,
                guard,
                filter,
                mode,
                iter,
                ..
            } if printable(*binding, *binding_name) => (
                thread,
                mutable,
                body,
                coordinates,
                guard,
                filter,
                LaneClauseKind::Single {
                    mode: *mode,
                    source: iter,
                    binder: (*binding, *binding_name),
                },
            ),
            HirExpressionKind::ForLockstep {
                thread: Some(thread),
                mutable,
                bindings,
                body,
                coordinates,
                guard,
                filter,
                sources,
                ..
            } if !bindings.is_empty()
                && bindings.iter().all(|&(def, name)| printable(def, name)) =>
            {
                (
                    thread,
                    mutable,
                    body,
                    coordinates,
                    guard,
                    filter,
                    LaneClauseKind::Lockstep {
                        sources,
                        binders: bindings,
                    },
                )
            }
            _ => return None,
        };
        Some(LaneClause {
            expr,
            thread: *thread,
            mutable: *mutable,
            body,
            coordinates,
            guard: guard.as_ref(),
            filter: filter.as_deref(),
            kind,
        })
    }

    /// Count the leading statements re-sugared as coordinates or binder conversions.
    fn lane_clause_prefix(&self, clause: &LaneClause<'_>) -> Option<usize> {
        let mut skip = usize::from(self.range_coord_for(clause.expr).is_some());
        let binders = match &clause.kind {
            LaneClauseKind::Single { binder, .. } => std::slice::from_ref(binder),
            LaneClauseKind::Lockstep { binders, .. } => binders,
        };
        for &(def, name) in binders {
            if let Some((_, _, index)) = self.itera_conversion(clause.expr, def, name, clause.body)
            {
                if index != skip {
                    return None;
                }
                skip += 1;
            }
        }
        Some(skip)
    }

    /// Collect contiguous clauses of one lane domain, never crossing authored statements.
    fn filum_comma_chain<'a>(&self, expression: &'a HirExpression) -> Option<Vec<LaneClause<'a>>> {
        let mut chain = vec![self.lane_clause(expression)?];
        while let Some(current) = chain.last() {
            if current.guard.is_some()
                || current.filter.is_some()
                || current.body.expr.is_some()
                || current.body.breakable.is_some()
            {
                break;
            }
            let Some(skip) = self.lane_clause_prefix(current) else {
                break;
            };
            let Some([statement]) = current.body.statements.get(skip..) else {
                break;
            };
            let HirStatementKind::Expr(nested) = &statement.kind else {
                break;
            };
            let Some(next) = self.lane_clause(nested) else {
                break;
            };
            if next.thread != current.thread || next.mutable != current.mutable {
                break;
            }
            chain.push(next);
        }
        (chain.len() > 1).then_some(chain)
    }

    /// Emit one source clause of an `itera` head, preserving authored implied ranges.
    pub(super) fn write_itera_clause_source<S: KeywordSurface>(
        &self,
        mode: HirForMode,
        iter: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if mode == HirForMode::Range
            && let Some((kind, end, step)) = implied_range_parts(iter)
        {
            // Loop heads admit additive expressions; weaker operators need grouping.
            self.write_implied_range_clause(kind, end, step, 9, env, writer);
            return;
        }
        writer.write(match mode {
            HirForMode::From => env.surface.keyword(TokenKind::Ex),
            HirForMode::Ref => env.surface.keyword(TokenKind::De),
            HirForMode::Range
                if matches!(
                    iter.kind,
                    HirExpressionKind::Range {
                        descending: true,
                        ..
                    }
                ) =>
            {
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::Retro)
            }
            HirForMode::Range => env.surface.contextual_keyword(radix_lexer::KeywordId::Ab),
        });
        writer.write(" ");
        if let HirExpressionKind::Path(def_id) = &iter.kind
            && self.presentation.decls.ordo_enums.contains_key(def_id)
        {
            writer.write(&self.name_for_def_imported(*def_id, env.names));
        } else {
            self.write_expr_env(iter, env, writer);
        }
    }

    /// Emit a reduction or scan directive without localizing its mode word.
    pub(crate) fn write_reduction_thread_clause(
        &self,
        authored: Option<radix_hir::HirFilumDirective>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(mode) = authored {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Filum));
            writer.write(match mode {
                radix_hir::HirFilumDirective::Lane => " lane",
                radix_hir::HirFilumDirective::Ordered => " ordered",
            });
        }
    }

    /// Emit the authored thread directive clause, if present.
    pub(super) fn write_thread_clause(
        &self,
        authored: Option<radix_hir::HirFilumMode>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(mode) = authored {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Filum));
            writer.write(match mode {
                radix_hir::HirFilumMode::Lane => " lane",
                radix_hir::HirFilumMode::Group => " group",
            });
        }
    }
}

/// Project resolved expression/local types and canonical `MethodCall` names from
/// checked field-walk `steps` onto a clone of `authored_body` keyed by span.
pub(super) fn project_step_facts_onto_authored_body(
    authored_body: &HirBlock,
    steps: &[HirFieldStep],
) -> HirBlock {
    let mut collector = StepFactCollector::default();
    for step in steps {
        collector.visit_block(&step.body);
    }
    let mut body = authored_body.clone();
    let mut projector = AuthoredBodyFactProjector { facts: &collector };
    projector.visit_block_mut(&mut body);
    body
}

#[inline]
fn span_key(span: Span) -> (u32, u32) {
    (span.start, span.end)
}

#[derive(Default)]
struct StepFactCollector {
    expr_types: FxHashMap<(u32, u32), TypeId>,
    local_types: FxHashMap<(u32, u32), TypeId>,
    method_names: FxHashMap<(u32, u32), Symbol>,
}

impl HirVisitor for StepFactCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        let key = span_key(expr.span);
        if let Some(ty) = expr.ty {
            self.expr_types.entry(key).or_insert(ty);
        }
        if let HirExpressionKind::MethodCall(_, name, ..) = &expr.kind {
            self.method_names.entry(key).or_insert(*name);
        }
        if let HirExpressionKind::ForFields { source, steps, .. } = &expr.kind {
            // Skip `authored_body` (which is untyped and retains authored
            // spellings) so checked `steps` win for nested field walks.
            self.visit_expr(source);
            for step in steps {
                self.visit_block(&step.body);
            }
        } else {
            walk_expr(self, expr);
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(ty) = local.ty
        {
            self.local_types.entry(span_key(stmt.span)).or_insert(ty);
        }
        walk_stmt(self, stmt);
    }
}

struct AuthoredBodyFactProjector<'a> {
    facts: &'a StepFactCollector,
}

impl HirVisitorMut for AuthoredBodyFactProjector<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        walk_expr_mut(self, expr);
        let key = span_key(expr.span);
        if expr.ty.is_none()
            && let Some(&ty) = self.facts.expr_types.get(&key)
        {
            expr.ty = Some(ty);
        }
        if let HirExpressionKind::MethodCall(_, name, ..) = &mut expr.kind
            && let Some(&resolved) = self.facts.method_names.get(&key)
        {
            *name = resolved;
        }
    }

    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        walk_stmt_mut(self, stmt);
        if let HirStatementKind::Local(local) = &mut stmt.kind
            && local.ty.is_none()
            && let Some(&ty) = self.facts.local_types.get(&span_key(stmt.span))
        {
            local.ty = Some(ty);
        }
    }
}
