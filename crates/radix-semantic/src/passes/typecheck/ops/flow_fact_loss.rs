//! Performance warning checks (`W0074` / `W0075`) for lost static range or axis
//! facts inside kernels and `for … thread lane` bodies.
//!
//! Trigger 1 (`W0074`, [`DiagnosticId::KernelConversionFactLost`]) fires on fallback
//! (`⊥`) or lossy (`wrapping` / `saturating`) integer conversions applied to a `size`
//! parameter or proven-bounded integer when the conversion weakens its `IntRange` or
//! drops a symbolic axis identity.
//!
//! Trigger 2 (`W0075`, [`DiagnosticId::KernelFlowFactLost`]) fires on mutable stores,
//! `if`-joins, and `when` merges inside a kernel or `thread lane` body that degrade a
//! bounded or axis-linked integer binding/value. To avoid noise on ordinary loop
//! counters and accumulators, Trigger 2 suppresses losses unless the binding carried
//! a symbolic axis/extent bound or is read in a fact-sensitive position (tensor/list
//! index, loop bound, or divisor) anywhere in the body.

#[cfg(test)]
#[path = "flow_fact_loss_test.rs"]
mod flow_fact_loss_test;

use super::super::flow_range::{BoundKey, IntRange, RangeSnapshot};
use super::super::integer_range;
use super::TypeChecker;
use crate::{DefId, SemanticError, SemanticErrorKind, Type, TypeId};
use handroll::FxHashSet;
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirConversionRoute, HirExpression, HirExpressionKind, HirId};
use radix_lexer::{Span, Symbol};
use radix_types::IntPolicy;

/// Tracked state for deferred Trigger-2 (`W0075`) filtering within one body check.
#[derive(Clone, Debug, Default)]
pub(in crate::passes::typecheck) struct FactLossState {
    /// Nesting depth of active `for … thread lane` loop bodies (`HirFilumMode::Lane`).
    pub(in crate::passes::typecheck) thread_lane_body_depth: usize,
    /// Bindings read in fact-sensitive positions (index, loop bound, or divisor).
    sensitive_bindings: FxHashSet<DefId>,
    /// Expression IDs (e.g. `when` expressions) directly used in fact-sensitive positions.
    sensitive_exprs: FxHashSet<HirId>,
    /// Deferred Trigger-2 candidates flushed at the end of `check_program`.
    pending_flow_losses: Vec<PendingFlowFactLoss>,
}

/// One candidate `W0075` diagnostic recorded on a store, `if`-join, or `when` merge.
#[derive(Clone, Debug)]
struct PendingFlowFactLoss {
    /// Binding that lost range or axis knowledge, when tied to a local variable.
    target_def: Option<DefId>,
    /// Source-branch binding when a `when` merge lost precision on a read local before `let`/`mut` attachment.
    source_def: Option<DefId>,
    /// Expression ID of a `when` merge before any enclosing `let`/`mut` attaches its `DefId`.
    expr_id: Option<HirId>,
    /// Whether the lost interval included a symbolic axis or live-length identity.
    lost_symbolic_axis: bool,
    /// Structured `{subject}` placeholder argument.
    subject: String,
    /// Diagnostic source span.
    span: Span,
}

impl TypeChecker<'_> {
    /// Whether semantic checking is currently inside a kernel body (any tier:
    /// `Default`, `relaxed`, or `unsafe`) or a `for … thread lane` loop body.
    pub(in crate::passes::typecheck) fn in_kernel_or_lane_body(&self) -> bool {
        self.body.posture.is_device_function() || self.flow.fact_loss.thread_lane_body_depth > 0
    }

    /// Record every binding and expression inside `expr` as fact-sensitive so
    /// deferred `W0075` candidates on index, loop-bound, or divisor reads surface.
    pub(in crate::passes::typecheck) fn mark_fact_sensitive_expr(&mut self, expr: &HirExpression) {
        struct Collector<'a> {
            bindings: &'a mut FxHashSet<DefId>,
            exprs: &'a mut FxHashSet<HirId>,
        }
        impl HirVisitor for Collector<'_> {
            fn visit_expr(&mut self, node: &HirExpression) {
                self.exprs.insert(node.id);
                if let HirExpressionKind::Path(def_id) = &node.kind {
                    self.bindings.insert(*def_id);
                }
                walk_expr(self, node);
            }
        }
        let mut collector = Collector {
            bindings: &mut self.flow.fact_loss.sensitive_bindings,
            exprs: &mut self.flow.fact_loss.sensitive_exprs,
        };
        collector.visit_expr(expr);
    }

    /// Record a `for` / `for range` / `for lockstep` iterator's endpoints as fact-sensitive.
    pub(in crate::passes::typecheck) fn mark_loop_bounds_fact_sensitive(
        &mut self,
        iter: &HirExpression,
    ) {
        if let HirExpressionKind::Range {
            start, end, step, ..
        } = &iter.kind
        {
            self.mark_fact_sensitive_expr(start);
            self.mark_fact_sensitive_expr(end);
            if let Some(step) = step {
                self.mark_fact_sensitive_expr(step);
            }
        }
    }

    /// Snapshot how many pending `W0075` candidates exist before checking branches.
    pub(in crate::passes::typecheck) fn fact_loss_checkpoint(&self) -> usize {
        self.flow.fact_loss.pending_flow_losses.len()
    }

    /// Attach a local binding `DefId` to a `when` merge candidate used as its initializer/RHS.
    ///
    /// WHY: `when` expressions are checked before their enclosing `let`/`mut` local or
    /// assignment attaches `def_id`, so connecting them here lets the noise guard know
    /// whether the bound local is later indexed, bounded in a loop, or used as a divisor.
    pub(in crate::passes::typecheck) fn attach_fact_loss_binding(
        &mut self,
        expr: &HirExpression,
        def_id: DefId,
    ) {
        let name = self.binding_display_name(def_id);
        for pending in &mut self.flow.fact_loss.pending_flow_losses {
            if pending.expr_id == Some(expr.id) {
                pending.target_def = Some(def_id);
                if let Some(ref resolved) = name {
                    pending.subject.clone_from(resolved);
                }
            }
        }
    }

    /// Trigger 1 (`W0074`): inspect an explicit conversion `source ↦ target [⊥ recovery]`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::passes::typecheck) fn check_explicit_conversion_fact_loss(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        route: &Option<HirConversionRoute>,
        result_ty: TypeId,
        span: Span,
    ) {
        if !self.in_kernel_or_lane_body()
            || self.expr_handoff.probing_conversion_policy
            || result_ty == self.error_type
            || integer_range::is_const_int(source)
        {
            return;
        }
        if !self.is_integer_expr(source) || !self.is_integer_or_ranged_target(target_resolved) {
            return;
        }
        let has_fallback = recovery.is_some();
        let has_lossy_target = self.is_lossy_integer_target(target_resolved)
            || !self.is_value_preserving_integer_target(target_resolved);
        if !has_fallback && !has_lossy_target {
            return;
        }
        let before = self.source_range_without_self_binding(source);
        let is_size_param = self.source_is_size_param(source);
        if !is_size_param && !self.has_proven_static_fact(&before, source_ty) {
            return;
        }
        let after = self
            .integer_conversion_range(target_resolved, source, recovery, params, route.is_none())
            .or_else(|| self.integer_slot_range(target_resolved))
            .unwrap_or_default();
        if self.range_weakened_or_axis_dropped(&before, &after, None) {
            let subject = self.describe_expr_subject(source, source_ty);
            self.emit_kernel_conversion_fact_loss(subject, span);
        }
    }

    /// Trigger 1 (`W0074`): inspect an implicit store conversion into a lossy integer cell
    /// (`wrapping<W>` / `saturating<W>` or lossy ranged cell).
    pub(in crate::passes::typecheck) fn check_implicit_lossy_store_fact_loss(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target: TypeId,
    ) {
        if !self.in_kernel_or_lane_body()
            || self.expr_handoff.probing_conversion_policy
            || integer_range::is_const_int(source)
        {
            return;
        }
        if !self.is_integer_expr(source) || !self.is_lossy_integer_target(target) {
            return;
        }
        let before = self.source_range_without_self_binding(source);
        let is_size_param = self.source_is_size_param(source);
        if !is_size_param && !self.has_proven_static_fact(&before, source_ty) {
            return;
        }
        let after = self.integer_slot_range(target).unwrap_or_default();
        if self.range_weakened_or_axis_dropped(&before, &after, None) {
            let subject = self.describe_expr_subject(source, source_ty);
            self.emit_kernel_conversion_fact_loss(subject, source.span);
        }
    }

    /// Trigger 2 (`W0075`): check a bare-binding store `target ← assigned_range`.
    pub(in crate::passes::typecheck) fn check_assign_fact_loss(
        &mut self,
        target: &HirExpression,
        before_range: Option<&IntRange>,
        after_range: &IntRange,
    ) {
        if !self.in_kernel_or_lane_body() {
            return;
        }
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return;
        };
        let Some(before) = before_range else {
            return;
        };
        let Some(binding) = self.lookup_binding(*def_id) else {
            return;
        };
        if !self.is_plain_integer(binding.ty) {
            return;
        }
        if self.range_weakened_or_axis_dropped(before, after_range, Some(*def_id)) {
            let lost_symbolic_axis = self.lost_symbolic_axis_fact(before, after_range);
            let subject = self
                .binding_display_name(*def_id)
                .unwrap_or_else(|| self.format_type_for_diagnostic(binding.ty));
            self.flow
                .fact_loss
                .pending_flow_losses
                .push(PendingFlowFactLoss {
                    target_def: Some(*def_id),
                    source_def: None,
                    expr_id: None,
                    lost_symbolic_axis,
                    subject,
                    span: target.span,
                });
        }
    }

    /// Trigger 2 (`W0075`): check an `if`-statement join and discard tentative inner-branch
    /// store warnings when the enclosing `if` preserves or strengthens pre-`if` bounds
    /// (e.g. `if n ≻ c_len { n ← c_len }; if n ≺ 0 { n ← 0 }`).
    pub(in crate::passes::typecheck) fn check_if_join_fact_loss(
        &mut self,
        checkpoint: usize,
        incoming_bindings: &handroll::FxHashMap<DefId, super::super::BindingInfo>,
        incoming_ranges: &RangeSnapshot,
        joined_ranges: &RangeSnapshot,
        cond_span: Span,
    ) {
        if !self.in_kernel_or_lane_body() {
            return;
        }
        // Step 1: Remove tentative inner-branch `mut`-store losses for pre-existing bindings
        // whose pre-`if` interval survived or became stronger after the join.
        let mut coalesced_defs: FxHashSet<DefId> = FxHashSet::default();
        let mut idx = checkpoint;
        while idx < self.flow.fact_loss.pending_flow_losses.len() {
            let keep = match self.flow.fact_loss.pending_flow_losses[idx].target_def {
                Some(def_id) if incoming_bindings.contains_key(&def_id) => {
                    let before = incoming_ranges.fact(def_id);
                    let after = joined_ranges.fact(def_id);
                    let degraded = match (before, after) {
                        (Some(b), Some(a)) => {
                            self.range_weakened_or_axis_dropped(b, a, Some(def_id))
                        }
                        (Some(b), None) => !b.is_unbounded(),
                        (None, _) => false,
                    };
                    if degraded {
                        // Keep at most the first branch-store diagnostic for `def_id` across
                        // this `if` and suppress a duplicate join diagnostic on the same binding.
                        coalesced_defs.insert(def_id)
                    } else {
                        false
                    }
                }
                _ => true,
            };
            if keep {
                idx += 1;
            } else {
                self.flow.fact_loss.pending_flow_losses.remove(idx);
            }
        }

        // Step 2: Emit `W0075` for any pre-existing integer binding degraded by the join
        // itself (unless already captured by a coalesced inner-branch store above).
        let mut defs: Vec<DefId> = incoming_bindings.keys().copied().collect();
        defs.sort_unstable_by_key(|def_id| def_id.0);
        for def_id in defs {
            if coalesced_defs.contains(&def_id) {
                continue;
            }
            let Some(binding) = incoming_bindings.get(&def_id) else {
                continue;
            };
            if !self.is_plain_integer(binding.ty) {
                continue;
            }
            let Some(before) = incoming_ranges.fact(def_id) else {
                continue;
            };
            let after = joined_ranges.fact(def_id).cloned().unwrap_or_default();
            if self.range_weakened_or_axis_dropped(before, &after, Some(def_id)) {
                let lost_symbolic_axis = self.lost_symbolic_axis_fact(before, &after);
                let subject = self
                    .binding_display_name(def_id)
                    .unwrap_or_else(|| self.format_type_for_diagnostic(binding.ty));
                self.flow
                    .fact_loss
                    .pending_flow_losses
                    .push(PendingFlowFactLoss {
                        target_def: Some(def_id),
                        source_def: None,
                        expr_id: None,
                        lost_symbolic_axis,
                        subject,
                        span: cond_span,
                    });
            }
        }
    }

    /// Trigger 2 (`W0075`): check a value-producing `when` expression merge against both
    /// incoming branches' ranges while allowing literal/exact clamp endpoints that succeed.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::passes::typecheck) fn check_when_merge_fact_loss(
        &mut self,
        expr_id: HirId,
        then_expr: Option<&HirExpression>,
        else_expr: Option<&HirExpression>,
        then_range: Option<&IntRange>,
        else_range: Option<&IntRange>,
        joined: &IntRange,
        result_ty: TypeId,
        span: Span,
    ) {
        if !self.in_kernel_or_lane_body() || !self.is_integer(result_ty) {
            return;
        }
        let (Some(te), Some(ee), Some(tr), Some(er)) =
            (then_expr, else_expr, then_range, else_range)
        else {
            return;
        };
        let branches = [(te, tr), (ee, er)];
        for (branch_expr, branch_range) in branches {
            if integer_range::is_const_int(branch_expr) {
                continue;
            }
            if !self.when_branch_degraded(branch_range, joined) {
                continue;
            }
            let lost_symbolic_axis = self.lost_symbolic_axis_fact(branch_range, joined);
            let source_def = match &branch_expr.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            };
            let subject = self.describe_expr_subject(branch_expr, result_ty);
            self.flow
                .fact_loss
                .pending_flow_losses
                .push(PendingFlowFactLoss {
                    target_def: None,
                    source_def,
                    expr_id: Some(expr_id),
                    lost_symbolic_axis,
                    subject,
                    span,
                });
            break;
        }
    }

    /// Flush deferred Trigger-2 (`W0075`) candidates after checking the entire module,
    /// keeping only losses on symbolic axis/extent bounds or fact-sensitive bindings.
    pub(in crate::passes::typecheck) fn flush_flow_fact_loss_warnings(&mut self) {
        let pending = std::mem::take(&mut self.flow.fact_loss.pending_flow_losses);
        let mut emitted: FxHashSet<(u32, u32, String)> = FxHashSet::default();
        for candidate in pending {
            let is_sensitive_def = candidate
                .target_def
                .is_some_and(|def_id| self.flow.fact_loss.sensitive_bindings.contains(&def_id))
                || candidate
                    .source_def
                    .is_some_and(|def_id| self.flow.fact_loss.sensitive_bindings.contains(&def_id));
            let is_sensitive_expr = candidate
                .expr_id
                .is_some_and(|hir_id| self.flow.fact_loss.sensitive_exprs.contains(&hir_id));
            if !(candidate.lost_symbolic_axis || is_sensitive_def || is_sensitive_expr) {
                continue;
            }
            if !emitted.insert((
                candidate.span.start,
                candidate.span.end,
                candidate.subject.clone(),
            )) {
                continue;
            }
            self.errors.push(
                SemanticError::from_id(
                    DiagnosticId::KernelFlowFactLost,
                    SemanticErrorKind::Warning(crate::WarningKind::KernelFlowFactLost),
                    candidate.span,
                )
                .with_arg("subject", candidate.subject),
            );
        }
    }

    fn emit_kernel_conversion_fact_loss(&mut self, subject: String, span: Span) {
        self.errors.push(
            SemanticError::from_id(
                DiagnosticId::KernelConversionFactLost,
                SemanticErrorKind::Warning(crate::WarningKind::KernelConversionFactLost),
                span,
            )
            .with_arg("subject", subject),
        );
    }

    fn when_branch_degraded(&self, branch_range: &IntRange, joined: &IntRange) -> bool {
        let b_norm = branch_range.clone().normalized();
        let j_norm = joined.clone().normalized();
        // EDGE: a clamp branch returning an exact value `K` (such as `c_len` in
        // `when n0 ≻ c_len then c_len else n0`) succeeds whenever the joined range
        // preserves at least one bound against `K`. Only when `joined` drops both sides
        // (e.g. `when flag then c_len else unk`) was the fact lost.
        if let (Some(lo), Some(hi)) = (&b_norm.lo, &b_norm.hi)
            && !lo.strict
            && !hi.strict
            && lo.key == hi.key
            && b_norm.extra_hi.is_empty()
            && (j_norm.proves_at_least(&lo.key, false) || j_norm.proves_at_most(&hi.key, false))
        {
            return false;
        }
        self.range_weakened_or_axis_dropped(&b_norm, &j_norm, None)
    }

    /// True when `after` fails to prove at least one non-self lower/upper endpoint
    /// that `before` previously proved.
    fn range_weakened_or_axis_dropped(
        &self,
        before: &IntRange,
        after: &IntRange,
        exclude_binding: Option<DefId>,
    ) -> bool {
        let b = before.clone().normalized();
        let a = after.clone().normalized();
        if let Some(lo) = &b.lo
            && !Self::is_excluded_binding(&lo.key, exclude_binding)
            && !a.proves_at_least(&lo.key, lo.strict)
        {
            return true;
        }
        b.ceilings().any(|hi| {
            !Self::is_excluded_binding(&hi.key, exclude_binding)
                && !a.proves_at_most(&hi.key, hi.strict)
        })
    }

    fn lost_symbolic_axis_fact(&self, before: &IntRange, after: &IntRange) -> bool {
        let b = before.clone().normalized();
        let a = after.clone().normalized();
        let lo_lost = b.lo.as_ref().is_some_and(|ep| {
            self.key_carries_symbolic_axis(&ep.key) && !a.proves_at_least(&ep.key, ep.strict)
        });
        let hi_lost = b.ceilings().any(|ep| {
            self.key_carries_symbolic_axis(&ep.key) && !a.proves_at_most(&ep.key, ep.strict)
        });
        lo_lost || hi_lost
    }

    fn key_carries_symbolic_axis(&self, key: &BoundKey) -> bool {
        match key {
            BoundKey::Axis(_) | BoundKey::LiveLength { .. } => true,
            BoundKey::Binding(def_id) => {
                if self.fn_scope.size_params.contains_def(*def_id) {
                    return true;
                }
                self.flow.range_flow.get(*def_id).is_some_and(|r| {
                    r.lo.as_ref().is_some_and(|ep| {
                        matches!(ep.key, BoundKey::Axis(_) | BoundKey::LiveLength { .. })
                    }) || r
                        .ceilings()
                        .any(|ep| matches!(ep.key, BoundKey::Axis(_) | BoundKey::LiveLength { .. }))
                })
            }
            BoundKey::Const(_) => false,
        }
    }

    fn is_excluded_binding(key: &BoundKey, exclude_binding: Option<DefId>) -> bool {
        matches!((key, exclude_binding), (BoundKey::Binding(id), Some(ex)) if *id == ex)
    }

    fn source_range_without_self_binding(&self, source: &HirExpression) -> IntRange {
        let range = self.range_of_expr(source);
        let HirExpressionKind::Path(def_id) = &source.kind else {
            return range;
        };
        if self.size_param_bound(*def_id).is_some() {
            return range;
        }
        super::super::flow_range_produce::filter_range_subjects(range, |key_def| key_def != *def_id)
    }

    fn source_is_size_param(&self, source: &HirExpression) -> bool {
        match &source.kind {
            HirExpressionKind::Path(def_id) => self.size_param_bound(*def_id).is_some(),
            _ => false,
        }
    }

    fn has_proven_static_fact(&self, range: &IntRange, source_ty: TypeId) -> bool {
        if range
            .lo
            .as_ref()
            .is_some_and(|ep| !matches!(ep.key, BoundKey::Const(_)))
            || range
                .ceilings()
                .any(|ep| !matches!(ep.key, BoundKey::Const(_)))
        {
            return true;
        }
        let Some(carrier) = self.integer_slot_range(source_ty) else {
            return !range.is_unbounded();
        };
        self.range_weakened_or_axis_dropped(range, &carrier, None)
    }

    fn is_integer_or_ranged_target(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, payload) = self.types.peel_access_marker(resolved);
        self.is_integer(payload)
    }

    fn is_lossy_integer_target(&self, ty: TypeId) -> bool {
        let mut resolved = self.resolve_inferred_type(ty);
        loop {
            resolved = self.types.peel_access_marker(resolved).1;
            if let Some(policy) = self
                .types
                .ranged_int_parts(resolved)
                .map(|(policy, _, _, _)| policy)
                .or_else(|| {
                    self.types
                        .witness_ranged_parts(resolved)
                        .map(|(policy, _, _, _)| policy)
                })
            {
                return match policy {
                    IntPolicy::Wrapping | IntPolicy::Saturating => true,
                    IntPolicy::Trapping => false,
                };
            }
            match self.types.get(resolved) {
                Type::Alias(_, inner) => resolved = self.resolve_inferred_type(*inner),
                Type::ModularWord(_) | Type::SaturatingWord(_) => return true,
                _ => return false,
            }
        }
    }

    fn describe_expr_subject(&self, expr: &HirExpression, fallback_ty: TypeId) -> String {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self
                .binding_display_name(*def_id)
                .unwrap_or_else(|| self.format_type_for_diagnostic(fallback_ty)),
            _ => self.format_type_for_diagnostic(fallback_ty),
        }
    }

    fn binding_display_name(&self, def_id: DefId) -> Option<String> {
        let sym = self
            .binding_names
            .get(&def_id)
            .copied()
            .or_else(|| self.fn_scope.size_params.name_for_def(def_id))
            .or_else(|| self.resolver.get_symbol(def_id).map(|symbol| symbol.name))?;
        let interner = self.interner?;
        Some(interner.resolve(sym).to_string())
    }
}
