//! Reduction, carried-state reduction, scan, and sort expression emission.
//!
//! Covers `Reduction`, `CarriedReduce`, `Scan`, `Sort`, paired binder/body clauses,
//! carried-reduction nest unwrapping, and scan binder conversion recovery.

use super::EmitEnv;
use super::loops::{
    implied_range_parts, loop_binder_keyword, project_step_facts_onto_authored_body,
    write_loop_binder_marker,
};
use crate::state::ExprWitnessFlags;
use crate::surface::KeywordSurface;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLocal, HirReductionOp,
    HirScanTotal, HirSortDirection, HirSortSource, HirStatementKind,
};
use radix_lexer::{Symbol, TokenKind};

/// Borrowed payload of a `CarriedReduce` expression.
#[derive(Clone, Copy)]
pub(super) struct CarriedReduceSpec<'a> {
    pub(super) init: &'a HirExpression,
    pub(super) carry: (DefId, Symbol),
    pub(super) levels: usize,
    pub(super) nest: &'a HirExpression,
}

/// Paired binder, filter, and body clause shared by `Reduction` and `Sort`.
///
/// Only constructed when both binder and body are present, making half-present
/// clauses unrepresentable.
struct BinderBodyClause<'a> {
    binder: Symbol,
    pattern: Option<&'a radix_hir::HirDestructurePattern>,
    extra_binders: &'a [(DefId, Symbol)],
    filter: Option<&'a HirExpression>,
    conversion: Option<&'a HirExpression>,
    extra_conversions: &'a [Option<&'a HirExpression>],
    body: &'a HirBlock,
    mutable: bool,
    allow_compact_therefore: bool,
}

/// Source clause extracted from one level of a carried-state reduction nest.
enum CarriedLevelSource<'a> {
    /// Ordinary single-source `from` / `ref` / `range` (or implied-range) clause.
    Single {
        mode: HirForMode,
        iter: &'a HirExpression,
    },
    /// Lockstep `from s0 and s1 ...` series.
    Lockstep(&'a [HirExpression]),
    /// Legacy comma-separated range product.
    Ranges(&'a [HirExpression]),
}

/// Binder shape extracted from one level of a carried-state reduction nest.
enum CarriedLevelBinder<'a> {
    /// Single element binder (possibly synthetic when authored as `?` or omitted).
    Single(Symbol),
    /// Authored array/object destructuring pattern re-sugared from leading locals.
    Destructure(&'a radix_hir::HirDestructurePattern),
    /// Lockstep binder series joined with `cum`.
    Lockstep(&'a [(DefId, Symbol)]),
    /// Range-product binder series joined with `,`.
    Ranges(&'a [(DefId, Symbol)]),
}

/// One level of a carried-state reduction head rebuilt from `levels`/`nest`.
struct CarriedReduceLevel<'a> {
    source: CarriedLevelSource<'a>,
    coordinates: Vec<(DefId, Symbol)>,
    binder: CarriedLevelBinder<'a>,
    mutable: bool,
}

/// Leaf body of a carried-state reduction together with the statement offset
/// past any re-sugared destructuring locals.
enum CarriedLeafBody<'a> {
    Borrowed(&'a HirBlock, usize),
    Owned(HirBlock, usize),
}

impl CarriedLeafBody<'_> {
    fn as_parts(&self) -> (&HirBlock, usize) {
        match self {
            Self::Borrowed(block, start) => (block, *start),
            Self::Owned(block, start) => (block, *start),
        }
    }
}

/// Result of extracting one loop level during carried-reduce nest collection.
struct CollectedStep<'a> {
    level: CarriedReduceLevel<'a>,
    body: CarriedLeafBody<'a>,
    next_nest: Option<&'a HirExpression>,
}

impl crate::FaberCodegen<'_> {
    /// Emit a `Reduction` expression (`∑`/`∏`/`∀`/`∃`/`⊓`/`⊔` or `reducta via <op> ...`).
    pub(super) fn write_reduction_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            group,
            filum: thread_clause,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } = &expr.kind
        else {
            return;
        };

        let pattern = self
            .destructure_run(prelude)
            .and_then(|(witness, subject)| {
                let (id, _) = (*binding)?;
                (lockstep.is_empty() && raw_binding.is_none() && witness.stmt_ids.len() == prelude.len()
                    && matches!(subject.kind, HirExpressionKind::Path(subject_id) if subject_id == id))
                    .then_some(&witness.pattern)
            });
        let (conversion, extra_conversions) = if pattern.is_some() {
            (None, vec![None; lockstep.len()])
        } else {
            self.find_reduction_binder_conversions(expr)
        };
        self.write_reduction_head(
            *op,
            expr.id,
            body.is_some() || filter.is_some(),
            env.surface,
            writer,
        );
        writer.write(" ");
        self.write_reduction_source(source, true, env, writer);
        for extra in lockstep {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Cum));
            writer.write(" ");
            self.write_reduction_source(&extra.source, false, env, writer);
        }
        self.write_apud_coordinates_for_opt(
            expr.id,
            coordinates,
            body.as_ref(),
            env.surface,
            writer,
        );
        if let Some(group) = group {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Pro));
            writer.write(" ");
            self.write_expr_prec_env(group, 12, env, writer);
        }
        self.write_reduction_thread_clause(*thread_clause, env.surface, writer);
        let extra_binders: Vec<(DefId, Symbol)> =
            lockstep.iter().map(|item| item.binding).collect();
        if let (Some((_, binder)), Some(body)) = (*binding, body.as_ref()) {
            self.write_binder_body_clause(
                &BinderBodyClause {
                    binder,
                    pattern,
                    extra_binders: &extra_binders,
                    filter: filter.as_deref(),
                    conversion,
                    extra_conversions: &extra_conversions,
                    body,
                    mutable: *mutable,
                    allow_compact_therefore: identity.is_none(),
                },
                env,
                writer,
            );
        }
        if let Some(identity) = identity {
            writer.write(" ");
            writer.write("⁇");
            // A grouped extremum's fill was authored as `coalesce each` / `⁇ each`.
            if self
                .presentation
                .expr_surface
                .has_flag(expr.id, ExprWitnessFlags::COALESCE_EACH)
            {
                writer.write(" ");
                writer.write(
                    env.surface
                        .contextual_keyword(radix_lexer::KeywordId::Singula),
                );
            }
            writer.write(" ");
            self.write_expr_env(identity, env, writer);
        }
    }

    /// Recover witnessed per-binder conversions that can be represented by head tails.
    fn find_reduction_binder_conversions<'a>(
        &self,
        expr: &'a HirExpression,
    ) -> (Option<&'a HirExpression>, Vec<Option<&'a HirExpression>>) {
        let HirExpressionKind::Reduction {
            lockstep,
            binding,
            body,
            mutable,
            prelude,
            raw_binding,
            ..
        } = &expr.kind
        else {
            return (None, Vec::new());
        };
        let id = expr.id;
        let binding = *binding;
        let raw = *raw_binding;
        let mutable = *mutable;
        let has_body = body.is_some();
        let witnesses = self.presentation.loops.reduction_preludes.get(&id);
        let any_raw = raw.is_some() || lockstep.iter().any(|extra| extra.raw_binding.is_some());
        if prelude.is_empty() && witnesses.is_none() && !any_raw {
            return (None, vec![None; lockstep.len()]);
        }
        let issue = if prelude.is_empty() && witnesses.is_some() {
            "reduction_prelude_witness_orphan"
        } else if !prelude.is_empty() && witnesses.is_none() {
            "reduction_prelude_witness_missing"
        } else {
            "reduction_prelude_witness_mismatch"
        };
        let valid = || {
            let [ids] = witnesses?.as_slice() else {
                return None;
            };
            if !has_body || ids.len() != prelude.len() {
                return None;
            }
            if ids
                .iter()
                .zip(prelude)
                .any(|(witness_id, stmt)| *witness_id != stmt.id)
            {
                return None;
            }
            let (primary_id, primary_name) = binding?;
            let mut authored_binders = Vec::with_capacity(1 + lockstep.len());
            authored_binders.push(primary_id);
            authored_binders.extend(lockstep.iter().map(|extra| extra.binding.0));

            let mut converted_slots = Vec::new();
            if let Some((raw_id, _)) = raw {
                converted_slots.push((None, primary_id, primary_name, raw_id));
            }
            for (index, extra) in lockstep.iter().enumerate() {
                if let Some((raw_id, _)) = extra.raw_binding {
                    converted_slots.push((Some(index), extra.binding.0, extra.binding.1, raw_id));
                }
            }
            if converted_slots.is_empty() || converted_slots.len() != prelude.len() {
                return None;
            }

            let mut primary_conversion = None;
            let mut extra_conversions = vec![None; lockstep.len()];
            let mut seen_raws = Vec::with_capacity(converted_slots.len());
            for ((slot_index, binder_id, binder_name, raw_id), statement) in
                converted_slots.into_iter().zip(prelude)
            {
                if authored_binders.contains(&raw_id) || seen_raws.contains(&raw_id) {
                    return None;
                }
                seen_raws.push(raw_id);
                let HirStatementKind::Local(local) = &statement.kind else {
                    return None;
                };
                if local.def_id != binder_id
                    || local.name != binder_name
                    || local.mutable != mutable
                    || local.is_await
                    || local.runtime_provided
                    || local.await_store.is_some()
                    || !matches!(local.size, radix_hir::HirLocalSize::None)
                {
                    return None;
                }
                let init = local.init.as_ref()?;
                let HirExpressionKind::Conversion {
                    source,
                    implicit: None,
                    ..
                } = &init.kind
                else {
                    return None;
                };
                if !matches!(source.kind, HirExpressionKind::Path(path_id) if path_id == raw_id) {
                    return None;
                }
                if let Some(index) = slot_index {
                    extra_conversions[index] = Some(init);
                } else {
                    primary_conversion = Some(init);
                }
            }
            Some((primary_conversion, extra_conversions))
        };
        if let Some(recovered) = valid() {
            return recovered;
        }
        self.record_type_emission_error(CodegenError {
            message: "reduction prelude cannot be re-emitted faithfully".into(),
            args: vec![DiagnosticArg::new("issue", issue)],
        });
        (None, vec![None; lockstep.len()])
    }

    /// Emit the reduction head glyph (`∑`/`∏`/`∀`/`∃`/`⊓`/`⊔`) or `reducta via <op>`.
    fn write_reduction_head(
        &self,
        op: HirReductionOp,
        id: HirId,
        has_body_or_filter: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let use_glyph = if self.format_style.is_preserve() {
            self.presentation
                .expr_surface
                .has_flag(id, crate::state::ExprWitnessFlags::GLYPH)
        } else {
            has_body_or_filter
        };
        let glyph = use_glyph.then_some(op).and_then(|op| match op {
            HirReductionOp::Sum => Some("∑"),
            HirReductionOp::Product => Some("∏"),
            HirReductionOp::All => Some("∀"),
            HirReductionOp::Any => Some("∃"),
            HirReductionOp::Min => Some("⊓"),
            HirReductionOp::Max => Some("⊔"),
            _ => None,
        });
        if let Some(glyph) = glyph {
            writer.write(glyph);
            return;
        }
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Reducta));
        writer.write(" ");
        writer.write(surface.keyword(TokenKind::Via));
        writer.write(" ");
        match op {
            HirReductionOp::Param(sym) => writer.write(self.interner.resolve(sym)),
            _ => {
                if let Some(id) = op.keyword_id() {
                    writer.write(surface.contextual_keyword(id));
                }
            }
        }
    }

    /// Emit a primary (`with_from = true`) or lockstep reduction source clause.
    fn write_reduction_source<S: KeywordSurface>(
        &self,
        source: &HirExpression,
        with_from: bool,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        if let Some((kind, end, step)) = implied_range_parts(source) {
            // Reduction heads admit unary expressions, not bare binary bounds.
            self.write_implied_range_clause(kind, end, step, 12, env, writer);
            return;
        }
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &source.kind
        {
            if *descending {
                writer.write(
                    env.surface
                        .contextual_keyword(radix_lexer::KeywordId::Retro),
                );
                writer.write(" ");
            } else if with_from {
                writer.write(env.surface.keyword(TokenKind::Ex));
                writer.write(" ");
            }
            self.write_expr_prec_env(start, 12, env, writer);
            writer.write(match kind {
                radix_hir::HirRangeKind::Exclusive => " ‥ ",
                radix_hir::HirRangeKind::Inclusive => " … ",
            });
            self.write_expr_prec_env(end, 12, env, writer);
            if let Some(step) = step {
                writer.write(" ");
                writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Per));
                writer.write(" ");
                self.write_expr_prec_env(step, 12, env, writer);
            }
        } else {
            if with_from {
                writer.write(env.surface.keyword(TokenKind::Ex));
                writer.write(" ");
            }
            self.write_expr_prec_env(source, 12, env, writer);
        }
    }

    /// Emit a `Scan` expression, restoring any lowered binder head conversion.
    pub(super) fn write_scan_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Scan {
            op,
            total,
            source,
            coordinates,
            group,
            order,
            directive,
            binding,
            body,
            ..
        } = &expr.kind
        else {
            return;
        };
        let conversion = self.find_scan_binder_conversion(expr.id, body);
        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Scan));
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Via));
        writer.write(" ");
        match op {
            HirReductionOp::Param(sym) => writer.write(self.interner.resolve(*sym)),
            _ => {
                if let Some(id) = op.keyword_id() {
                    writer.write(env.surface.contextual_keyword(id));
                }
            }
        }
        if !matches!(total, HirScanTotal::Inclusive) {
            writer.write(" ");
            writer.write(
                env.surface
                    .contextual_keyword(radix_lexer::KeywordId::ScanTotal),
            );
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(total.keyword_id()));
        }
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Ex));
        writer.write(" ");
        self.write_expr_prec_env(source, 12, env, writer);
        self.write_apud_coordinates(coordinates, env.surface, writer);
        if let Some(group) = group {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Pro));
            writer.write(" ");
            self.write_expr_prec_env(group, 12, env, writer);
        }
        writer.write(" ");
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::ScanOrder),
        );
        writer.write(" ");
        if let Some(id) = order.keyword_id() {
            writer.write(env.surface.contextual_keyword(id));
        }
        self.write_reduction_thread_clause(Some(*directive), env.surface, writer);
        writer.write(" ");
        writer.write(loop_binder_keyword(false, env.surface));
        writer.write(" ");
        writer.write(&self.symbol_to_string(conversion.map_or(binding.1, |(local, _)| local.name)));
        if let Some((_, conversion_expr)) = conversion {
            writer.write(" ↦ ");
            self.write_scan_conversion_tail(conversion_expr, env, writer);
        }
        self.write_scan_braced_body(body, conversion.map(|(local, _)| local.def_id), env, writer);
    }

    /// Find the lowered local carrying a scan head conversion, when witnessed in presentation.
    fn find_scan_binder_conversion<'a>(
        &self,
        expr_id: HirId,
        body: &'a HirBlock,
    ) -> Option<(&'a HirLocal, &'a HirExpression)> {
        let local_id = *self
            .presentation
            .loops
            .scan_binder_conversions
            .get(&expr_id)?;
        body.statements.iter().find_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            if local.def_id != local_id {
                return None;
            }
            let init = local.init.as_ref()?;
            matches!(init.kind, HirExpressionKind::Conversion { .. }).then_some((local, init))
        })
    }

    /// Emit the braced body of a `Scan`, filtering out a re-sugared head conversion local if present.
    fn write_scan_braced_body<S: KeywordSurface>(
        &self,
        body: &HirBlock,
        skip_local: Option<DefId>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let Some(skip_id) = skip_local else {
            self.write_braced_block_from(body, 0, true, true, env.names, env.surface, writer);
            return;
        };
        let mut authored_body = body.clone();
        authored_body.statements.retain(|statement| {
            !matches!(
                &statement.kind,
                HirStatementKind::Local(candidate) if candidate.def_id == skip_id
            )
        });
        self.write_braced_block_from(
            &authored_body,
            0,
            true,
            true,
            env.names,
            env.surface,
            writer,
        );
    }

    /// Emit only the target and policy tail of a scan binder's lowered conversion.
    fn write_scan_conversion_tail<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Conversion {
            target,
            params,
            recovery,
            ..
        } = &expr.kind
        else {
            return;
        };
        self.write_conversion_target_tail(
            expr.id,
            target,
            params,
            recovery.as_deref(),
            env,
            writer,
        );
    }

    /// Emit a `Sort` expression (`ordinata via <dir> ex/de <source> [binder body]`).
    pub(super) fn write_sort_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::Sort {
            direction,
            source_mode,
            source,
            binding,
            body,
            mutable,
        } = &expr.kind
        else {
            return;
        };
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Ordinata),
        );
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Via));
        writer.write(" ");
        match direction {
            HirSortDirection::Param(sym) => writer.write(self.interner.resolve(*sym)),
            _ => {
                if let Some(id) = direction.keyword_id() {
                    writer.write(env.surface.contextual_keyword(id));
                }
            }
        }
        writer.write(" ");
        writer.write(env.surface.keyword(match source_mode {
            HirSortSource::Values => TokenKind::Ex,
            HirSortSource::Keys => TokenKind::De,
        }));
        writer.write(" ");
        self.write_expr_prec_env(source, 12, env, writer);
        if let (Some((_, binder)), Some(body)) = (*binding, body.as_ref()) {
            self.write_binder_body_clause(
                &BinderBodyClause {
                    binder,
                    pattern: None,
                    extra_binders: &[],
                    filter: None,
                    conversion: None,
                    extra_conversions: &[],
                    body,
                    mutable: *mutable,
                    allow_compact_therefore: false,
                },
                env,
                writer,
            );
        }
    }

    /// Emit a keyed sort expression (`ordinata ex|de <source> secundum [<key> <triangle>, ...] [ab|ante|usque <expr>]`).
    pub(super) fn write_sort_keys_expr<S: KeywordSurface>(
        &self,
        expr: &HirExpression,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let HirExpressionKind::SortKeys {
            source_mode,
            source,
            keys,
            range,
        } = &expr.kind
        else {
            return;
        };
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Ordinata),
        );
        writer.write(" ");
        writer.write(env.surface.keyword(match source_mode {
            HirSortSource::Values => TokenKind::Ex,
            HirSortSource::Keys => TokenKind::De,
        }));
        writer.write(" ");
        self.write_expr_prec_env(source, 12, env, writer);
        writer.write(" ");
        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Secundum),
        );
        writer.write(" [");
        for (idx, key) in keys.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(self.interner.resolve(key.name));
            writer.write(" ");
            writer.write(key.direction.glyph());
        }
        writer.write("]");
        if let Some(range) = range {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(range.mode.keyword_id()));
            writer.write(" ");
            self.write_expr_prec_env(&range.expr, 12, env, writer);
        }
    }

    /// Emit the paired binder/body tail of a reduction or sort.
    fn write_binder_body_clause<S: KeywordSurface>(
        &self,
        clause: &BinderBodyClause<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        writer.write(" ");
        writer.write(loop_binder_keyword(clause.mutable, env.surface));
        writer.write(" ");
        if let Some(pattern) = clause.pattern {
            self.write_destructure_pattern(pattern, env.surface, writer);
        } else {
            writer.write(&self.symbol_to_string(clause.binder));
        }
        if let Some(conversion) = clause.conversion {
            writer.write(" ↦ ");
            self.write_scan_conversion_tail(conversion, env, writer);
        }
        for (index, &(_, extra)) in clause.extra_binders.iter().enumerate() {
            writer.write(" ");
            writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Cum));
            writer.write(" ");
            writer.write(&self.symbol_to_string(extra));
            if let Some(conversion) = clause.extra_conversions.get(index).copied().flatten() {
                writer.write(" ↦ ");
                self.write_scan_conversion_tail(conversion, env, writer);
            }
        }
        if let Some(filter) = clause.filter {
            writer.write(" ");
            writer.write(env.surface.keyword(TokenKind::Si));
            writer.write(" ");
            self.write_expr_env(filter, env, writer);
        }
        if clause.allow_compact_therefore
            && !self.format_style.is_canonical()
            && let Some(compact_expr) = self.ergo_return_expr(clause.body)
        {
            writer.write(" ∴ ");
            self.write_expr_env(compact_expr, env, writer);
            return;
        }
        self.write_braced_block_from(clause.body, 0, true, true, env.names, env.surface, writer);
    }

    /// Walk `levels` nested loop nodes of a `CarriedReduce` to recover each
    /// head clause, its `apud` coordinates, its binder shape, and the leaf body.
    fn collect_carried_reduce_levels<'a>(
        &'a self,
        nest: &'a HirExpression,
        levels: usize,
    ) -> Option<(Vec<CarriedReduceLevel<'a>>, CarriedLeafBody<'a>)> {
        if levels == 0 {
            return None;
        }
        let mut collected = Vec::with_capacity(levels);
        let mut current = nest;
        for depth in 0..levels {
            let is_leaf = depth + 1 == levels;
            let step = self.collect_carried_reduce_step(current, is_leaf)?;
            collected.push(step.level);
            if is_leaf {
                return Some((collected, step.body));
            }
            current = step.next_nest?;
        }
        None
    }

    /// Extract one loop level from `current` during carried-reduce nest unwrapping.
    fn collect_carried_reduce_step<'a>(
        &'a self,
        current: &'a HirExpression,
        is_leaf: bool,
    ) -> Option<CollectedStep<'a>> {
        match &current.kind {
            HirExpressionKind::For { .. } => self.collect_carried_itera_step(current, is_leaf),
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                body,
                mutable,
                ..
            } => Some(CollectedStep {
                level: CarriedReduceLevel {
                    source: CarriedLevelSource::Lockstep(sources),
                    coordinates: coordinates.clone(),
                    binder: CarriedLevelBinder::Lockstep(bindings),
                    mutable: *mutable,
                },
                body: CarriedLeafBody::Borrowed(body, 0),
                next_nest: (!is_leaf)
                    .then(|| single_nested_loop_expr(body, 0))
                    .flatten(),
            }),
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable,
                ..
            } => Some(CollectedStep {
                level: CarriedReduceLevel {
                    source: CarriedLevelSource::Ranges(ranges),
                    coordinates: Vec::new(),
                    binder: CarriedLevelBinder::Ranges(bindings),
                    mutable: *mutable,
                },
                body: CarriedLeafBody::Borrowed(body, 0),
                next_nest: (!is_leaf)
                    .then(|| single_nested_loop_expr(body, 0))
                    .flatten(),
            }),
            HirExpressionKind::ForFields {
                source,
                name_binding,
                name_binding_name,
                value_binding_name,
                authored_body,
                steps,
                ..
            } => {
                let body = if is_leaf && !steps.is_empty() {
                    CarriedLeafBody::Owned(
                        project_step_facts_onto_authored_body(authored_body, steps),
                        0,
                    )
                } else {
                    CarriedLeafBody::Borrowed(authored_body, 0)
                };
                Some(CollectedStep {
                    level: CarriedReduceLevel {
                        source: CarriedLevelSource::Single {
                            mode: HirForMode::From,
                            iter: source,
                        },
                        coordinates: vec![(*name_binding, *name_binding_name)],
                        binder: CarriedLevelBinder::Single(*value_binding_name),
                        mutable: false,
                    },
                    body,
                    next_nest: (!is_leaf)
                        .then(|| single_nested_loop_expr(authored_body, 0))
                        .flatten(),
                })
            }
            _ => None,
        }
    }

    /// Extract one `Itera` level, handling synthesized range coordinates and destructuring runs.
    fn collect_carried_itera_step<'a>(
        &'a self,
        current: &'a HirExpression,
        is_leaf: bool,
    ) -> Option<CollectedStep<'a>> {
        let HirExpressionKind::For {
            mode,
            coordinates,
            binding,
            binding_name,
            iter,
            body,
            mutable,
            ..
        } = &current.kind
        else {
            return None;
        };
        let range_witness = self.range_coord_for(current);
        let range_skip = usize::from(range_witness.is_some());
        let destructure = self
            .is_synthetic_itera_binder(*binding_name)
            .then(|| self.destructure_run(&body.statements[range_skip..]))
            .flatten()
            .filter(|(_, subject)| {
                matches!(subject.kind, HirExpressionKind::Path(def_id) if def_id == *binding)
            });
        let start = range_skip + destructure.map_or(0, |(binding, _)| binding.stmt_ids.len());
        let binder = match destructure {
            Some((binding, _)) => CarriedLevelBinder::Destructure(&binding.pattern),
            None => CarriedLevelBinder::Single(*binding_name),
        };
        let mut level_coordinates = coordinates.clone();
        if let Some(witness) = range_witness {
            level_coordinates.push((witness.local, witness.name));
        }
        Some(CollectedStep {
            level: CarriedReduceLevel {
                source: CarriedLevelSource::Single { mode: *mode, iter },
                coordinates: level_coordinates,
                binder,
                mutable: *mutable,
            },
            body: CarriedLeafBody::Borrowed(body, start),
            next_nest: (!is_leaf)
                .then(|| single_nested_loop_expr(body, start))
                .flatten(),
        })
    }

    /// Re-emit `reduce <clauses> [at [...]] carry <init> as <carry> [let <binders>] { <body> }`.
    pub(super) fn write_carried_reduce_expr<S: KeywordSurface>(
        &self,
        spec: CarriedReduceSpec<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        let Some((collected, leaf)) = self.collect_carried_reduce_levels(spec.nest, spec.levels)
        else {
            self.record_type_emission_error(CodegenError::impossible(
                "carried-state reduction nest does not match declared head depth",
                vec![DiagnosticArg::new("issue", "carried_reduce_malformed_nest")],
            ));
            return;
        };

        writer.write(
            env.surface
                .contextual_keyword(radix_lexer::KeywordId::Reducta),
        );
        writer.write(" ");
        for (index, level) in collected.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            self.write_carried_level_source(&level.source, env, writer);
        }

        let coordinates: Vec<(DefId, Symbol)> = collected
            .iter()
            .flat_map(|level| level.coordinates.iter().copied())
            .collect();
        self.write_apud_coordinates(&coordinates, env.surface, writer);

        writer.write(" ");
        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Fer));
        writer.write(" ");
        self.write_expr_env(spec.init, env, writer);
        writer.write(" ");
        writer.write(env.surface.keyword(TokenKind::Ut));
        writer.write(" ");
        let carry_sym = Self::resolved_binding_symbol(spec.carry.0, spec.carry.1, env.names);
        writer.write(&self.symbol_to_string(carry_sym));

        if self.carried_levels_have_authored_binder(&collected) {
            let mutable = collected.iter().any(|level| level.mutable);
            writer.write(" ");
            write_loop_binder_marker(writer, mutable, env.surface);
            writer.write(" ");
            for (index, level) in collected.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                self.write_carried_level_binder(&level.binder, env.surface, writer);
            }
        }

        let (leaf_body, leaf_start) = leaf.as_parts();
        self.write_braced_block_from(
            leaf_body,
            leaf_start,
            true,
            true,
            env.names,
            env.surface,
            writer,
        );
    }

    /// Whether any collected carried-reduce level carries a non-synthetic authored binder.
    fn carried_levels_have_authored_binder(&self, levels: &[CarriedReduceLevel<'_>]) -> bool {
        levels.iter().any(|level| match &level.binder {
            CarriedLevelBinder::Single(name) => !self.is_synthetic_itera_binder(*name),
            CarriedLevelBinder::Destructure(_) => true,
            CarriedLevelBinder::Lockstep(bindings) | CarriedLevelBinder::Ranges(bindings) => {
                bindings
                    .iter()
                    .any(|(_, name)| !self.is_synthetic_itera_binder(*name))
            }
        })
    }

    /// Emit one clause's source head for a carried-state reduction.
    fn write_carried_level_source<S: KeywordSurface>(
        &self,
        source: &CarriedLevelSource<'_>,
        env: &EmitEnv<'_, S>,
        writer: &mut CodeWriter,
    ) {
        match source {
            CarriedLevelSource::Single { mode, iter } => {
                self.write_itera_clause_source(*mode, iter, env, writer);
            }
            CarriedLevelSource::Lockstep(sources) => {
                let range_head = sources
                    .first()
                    .is_some_and(|source| matches!(source.kind, HirExpressionKind::Range { .. }));
                for (index, item) in sources.iter().enumerate() {
                    if index == 0 {
                        self.write_itera_clause_source(
                            if range_head {
                                HirForMode::Range
                            } else {
                                HirForMode::From
                            },
                            item,
                            env,
                            writer,
                        );
                    } else {
                        writer.write(" ");
                        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Cum));
                        writer.write(" ");
                        if let Some((kind, end, step)) = implied_range_parts(item) {
                            self.write_implied_range_clause(kind, end, step, 9, env, writer);
                        } else {
                            if matches!(
                                item.kind,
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
                            self.write_expr_env(item, env, writer);
                        }
                    }
                }
            }
            CarriedLevelSource::Ranges(ranges) => {
                for (index, range) in ranges.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    if matches!(
                        range.kind,
                        HirExpressionKind::Range {
                            descending: true,
                            ..
                        }
                    ) {
                        writer.write(
                            env.surface
                                .contextual_keyword(radix_lexer::KeywordId::Retro),
                        );
                    } else {
                        writer.write(env.surface.contextual_keyword(radix_lexer::KeywordId::Ab));
                    }
                    writer.write(" ");
                    self.write_expr_env(range, env, writer);
                }
            }
        }
    }

    /// Emit one clause's binder group for a carried-state reduction.
    fn write_carried_level_binder(
        &self,
        binder: &CarriedLevelBinder<'_>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match binder {
            CarriedLevelBinder::Single(name) => self.write_binder_symbol(*name, writer),
            CarriedLevelBinder::Destructure(pattern) => {
                self.write_destructure_pattern(pattern, surface, writer);
            }
            CarriedLevelBinder::Lockstep(bindings) => {
                let sep = format!(
                    " {} ",
                    surface.contextual_keyword(radix_lexer::KeywordId::Cum)
                );
                self.write_separated_binders(bindings, &sep, writer);
            }
            CarriedLevelBinder::Ranges(bindings) => {
                self.write_separated_binders(bindings, ", ", writer);
            }
        }
    }
}

/// Extract the sole nested loop expression after `start` leading statements in a block.
fn single_nested_loop_expr(block: &HirBlock, start: usize) -> Option<&HirExpression> {
    if block.expr.is_some() {
        return None;
    }
    let [statement] = block.statements.get(start..)? else {
        return None;
    };
    let HirStatementKind::Expr(nested) = &statement.kind else {
        return None;
    };
    Some(nested)
}
