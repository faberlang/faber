//! Performance warnings when a kernel or `thread lane` body discards a known
//! static range or symbolic axis bound (`W0074` and `W0075`).
//!
//! Active across all kernel tiers (`default`, `relaxed`, and `unsafe`) and
//! inside `for … thread lane` bodies; silent in ordinary host code.
//!
//! - `W0074` (`StaticFactLostConversion`) fires eagerly on fallback (`⊥`) or
//!   lossy (`wrapping` / `saturating`) conversions that discard a `size`
//!   parameter or proven-bounded integer's static range or axis identity.
//! - `W0075` (`StaticFactDegradedLocal`) records candidate degradations from
//!   `mut` stores, `if`-joins, and `when` merges, then flushes them at the end
//!   of the body after applying the noise guard: emit only when the binding
//!   carried a symbolic axis/extent bound or is read in a loop bound, tensor
//!   index, or divisor.

use handroll::FxHashSet;
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr};
use radix_hir::{DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId};
use radix_lexer::Span;
use radix_lexer::Symbol;

use super::flow_range::{BoundKey, Endpoint, IntRange, RangeSnapshot};
use super::flow_range_produce::pick_lower;
use super::{SemanticError, SemanticErrorKind, TypeChecker, TypeId};
use crate::WarningKind;

/// Snapshot saved while checking an `if` statement's branches so branch-local
/// clamps compare against the pre-`if` state rather than guard refinements.
pub(super) struct IfWarningFrame {
    incoming_ranges: RangeSnapshot,
    incoming_bindings: FxHashSet<DefId>,
    recorded_defs: FxHashSet<DefId>,
}

/// Candidate `W0075` event awaiting the end-of-body noise-guard check.
struct DegradedFactEvent {
    def_id: DefId,
    span: Span,
    had_axis_bound: bool,
}

/// Candidate `W0075` event from a `when` / `if` expression merge before its
/// enclosing local binding or assignment target `DefId` is known.
struct PendingWhenDegradation {
    span: Span,
    had_axis_bound: bool,
}

/// Per-checker accumulator for `W0075` candidates and enclosing `if` frames.
#[derive(Default)]
pub(super) struct FactWarningState {
    if_frames: Vec<IfWarningFrame>,
    events: Vec<DegradedFactEvent>,
    pending_when: handroll::FxHashMap<HirId, PendingWhenDegradation>,
}

impl FactWarningState {
    /// Save the active `if`-entry state before checking branch bodies.
    pub(super) fn push_if_frame(
        &mut self,
        incoming_ranges: RangeSnapshot,
        incoming_bindings: FxHashSet<DefId>,
    ) {
        self.if_frames.push(IfWarningFrame {
            incoming_ranges,
            incoming_bindings,
            recorded_defs: FxHashSet::default(),
        });
    }

    /// Restore the enclosing `if` frame and return the defs already warned in this `if`.
    pub(super) fn pop_if_frame(&mut self) -> FxHashSet<DefId> {
        self.if_frames
            .pop()
            .map(|frame| frame.recorded_defs)
            .unwrap_or_default()
    }

    /// Drop any pending `when` merge warning recorded for `expr_id`.
    pub(super) fn remove_pending_when(&mut self, expr_id: HirId) {
        self.pending_when.remove(&expr_id);
    }

    fn record_event(&mut self, def_id: DefId, span: Span, had_axis_bound: bool) {
        self.events.push(DegradedFactEvent {
            def_id,
            span,
            had_axis_bound,
        });
        for frame in &mut self.if_frames {
            frame.recorded_defs.insert(def_id);
        }
    }
}

/// Whether `endpoint` represents a real static fact rather than a binding's
/// own trivial self-identity (`BoundKey::Binding(self_def)`).
fn endpoint_is_non_self_fact(endpoint: &Endpoint, self_def: Option<DefId>) -> bool {
    match &endpoint.key {
        BoundKey::Const(_) | BoundKey::Axis(_) | BoundKey::LiveLength { .. } => true,
        BoundKey::Binding(def) => Some(*def) != self_def,
    }
}

/// Whether `range` contains any symbolic tensor-axis/extent endpoint.
fn range_has_axis(range: &IntRange) -> bool {
    range
        .lo
        .iter()
        .chain(range.ceilings())
        .any(|ep| matches!(ep.key, BoundKey::Axis(_)))
}

/// Whether `after` fails to prove any lower or upper constraint held by `before`.
fn range_loses_static_fact(before: &IntRange, after: &IntRange) -> bool {
    let before = before.clone().normalized();
    let after = after.clone().normalized();
    let lost_lo = match &before.lo {
        Some(lo) => !after.proves_at_least(&lo.key, lo.strict),
        None => false,
    };
    let lost_hi = before
        .ceilings()
        .any(|hi| !after.proves_at_most(&hi.key, hi.strict));
    lost_lo || lost_hi
}

/// Compare `before` and `after` via `hull_with_edges` so constant clamps (such
/// as `n ← 0` against a nonnegative size parameter `C`) do not report fake loss.
fn range_loses_static_fact_with_floor(
    before: &IntRange,
    after: &IntRange,
    before_snap: &RangeSnapshot,
    after_snap: &RangeSnapshot,
    binding_lo: &impl Fn(DefId) -> Option<i128>,
) -> bool {
    let before = before.clone().normalized();
    let after = after.clone().normalized();
    if before.is_unbounded() {
        return false;
    }
    let joined =
        RangeSnapshot::hull_with_edges(&[(&before, before_snap), (&after, after_snap)], binding_lo)
            .unwrap_or_default();
    range_loses_static_fact(&before, &joined)
}

/// Collect `DefId`s and `HirId`s read in loop bounds, tensor/array indices, or divisors.
#[derive(Default)]
struct FactSensitiveReadCollector {
    defs: FxHashSet<DefId>,
    exprs: FxHashSet<HirId>,
}

impl FactSensitiveReadCollector {
    fn collect_subtree(&mut self, expr: &HirExpression) {
        self.exprs.insert(expr.id);
        if let HirExpressionKind::Path(def_id) = expr.kind {
            self.defs.insert(def_id);
        }
        let mut sub = SubtreeCollector {
            defs: &mut self.defs,
            exprs: &mut self.exprs,
        };
        walk_expr(&mut sub, expr);
    }
}

struct SubtreeCollector<'a> {
    defs: &'a mut FxHashSet<DefId>,
    exprs: &'a mut FxHashSet<HirId>,
}

impl HirVisitor for SubtreeCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.exprs.insert(expr.id);
        if let HirExpressionKind::Path(def_id) = expr.kind {
            self.defs.insert(def_id);
        }
        walk_expr(self, expr);
    }
}

impl HirVisitor for FactSensitiveReadCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::ForRange { ranges, .. } => {
                for range in ranges {
                    self.collect_subtree(range);
                }
            }
            HirExpressionKind::For { iter, .. }
                if matches!(iter.kind, HirExpressionKind::Range { .. }) =>
            {
                self.collect_subtree(iter);
            }
            HirExpressionKind::Index(_, index) => {
                self.collect_subtree(index);
            }
            HirExpressionKind::Binary(HirBinOp::Div | HirBinOp::Mod, _, rhs) => {
                self.collect_subtree(rhs);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl TypeChecker<'_> {
    /// Whether the active checking position is inside a `kernel` (any tier,
    /// including `unsafe`) or a `for … thread lane` body.
    pub(super) fn in_kernel_or_thread_lane(&self) -> bool {
        self.body.posture.is_nucleum_entry()
            || self.control_stack.iter().any(|frame| {
                matches!(
                    frame,
                    super::expr::ControlFrame::Targetable { is_lane: true, .. }
                )
            })
    }

    /// Whether `expr` directly names a size parameter or index parameter.
    fn is_size_param_expr(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = self.peel_value_preserving(expr).kind else {
            return false;
        };
        self.fn_scope.size_params.contains_def(def_id)
            || self
                .resolver
                .get_symbol(def_id)
                .is_some_and(|sym| sym.kind == crate::SymbolKind::IndexParam)
    }

    /// Strip bare carrier-width endpoints (`i32::MIN`, `i32::MAX`, …) and bare
    /// `BoundKey::Binding(_)` aliases so unconstrained locals initialized from
    /// parameters (such as `mut i32 n ← active_cols`) are not mistaken for
    /// proven-bounded integers.
    fn strip_carrier_width_bounds(&self, mut range: IntRange, ty: TypeId) -> IntRange {
        let keep_endpoint = |ep: &Endpoint| !matches!(ep.key, BoundKey::Binding(_));
        range.lo = range.lo.take().filter(keep_endpoint);
        let ceilings: Vec<Endpoint> = range
            .ceilings()
            .filter(|ep| keep_endpoint(ep))
            .cloned()
            .collect();
        range.set_ceilings(ceilings);
        let Some(width) = self.plain_int_width(ty) else {
            return range;
        };
        let Some((decl_lo, decl_hi)) = width.integer_range() else {
            return range;
        };
        if let Some(lo) = &range.lo
            && lo.key == BoundKey::Const(decl_lo)
            && !lo.strict
        {
            range.lo = None;
        }
        let ceilings: Vec<Endpoint> = range
            .ceilings()
            .filter(|hi| !(hi.key == BoundKey::Const(decl_hi) && !hi.strict))
            .cloned()
            .collect();
        range.set_ceilings(ceilings);
        range
    }

    /// Static range/axis facts carried by `expr`, excluding bare carrier width
    /// and a binding's trivial self-identity (`Binding(self_def)`).
    fn static_fact_range_of_expr(&self, expr: &HirExpression) -> IntRange {
        let self_def = match self.peel_value_preserving(expr).kind {
            HirExpressionKind::Path(def_id) => Some(def_id),
            _ => None,
        };
        let symbolic = self.symbolic_range(expr);
        let cell = self.declared_cell_range(expr);
        let lo = pick_lower(
            symbolic
                .lo
                .into_iter()
                .filter(|ep| endpoint_is_non_self_fact(ep, self_def))
                .chain(cell.as_ref().and_then(|c| c.lo.clone())),
        );
        let mut ceilings: Vec<Endpoint> = symbolic
            .hi
            .into_iter()
            .chain(symbolic.extra_hi)
            .filter(|ep| endpoint_is_non_self_fact(ep, self_def))
            .collect();
        if let Some(cell) = cell {
            ceilings.extend(cell.hi.into_iter().chain(cell.extra_hi));
        }
        let mut out = IntRange {
            lo,
            hi: None,
            extra_hi: Vec::new(),
        };
        out.set_ceilings(ceilings);
        let out = out.normalized();
        if let Some(ty) = self.value_type(expr) {
            self.strip_carrier_width_bounds(out, ty)
        } else {
            out
        }
    }

    /// Trigger 1 (`W0074`): warn when a fallback (`⊥`) or lossy (`wrapping` /
    /// `saturating`) integer conversion inside a kernel or `thread lane` drops
    /// a known static range or symbolic axis bound.
    pub(super) fn warn_static_fact_lost_conversion(
        &mut self,
        source: &HirExpression,
        target_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        is_builtin_route: bool,
        span: Span,
    ) {
        if self.expr_handoff.probing_conversion_policy
            || !self.in_kernel_or_thread_lane()
            || !is_builtin_route
            || !params.is_empty()
        {
            return;
        }
        let resolved_target = self.peel_alias_chain(self.resolve_inferred_type(target_ty));
        let is_lossy_policy = self.is_policy_word(resolved_target);
        if !is_lossy_policy && recovery.is_none() {
            return;
        }
        if !self.is_integer_expr(source) {
            return;
        }
        let before = self.static_fact_range_of_expr(source);
        let is_size_param = self.is_size_param_expr(source);
        if !is_size_param && before.is_unbounded() {
            return;
        }
        let degraded = if is_lossy_policy {
            true
        } else if let Some(fallback) = recovery {
            if !self.is_value_preserving_integer_target(resolved_target) {
                false
            } else {
                let fallback_range = self.range_of_expr(fallback);
                let after = before.hull(&fallback_range).unwrap_or_default();
                range_loses_static_fact(&before, &after)
            }
        } else {
            false
        };
        if degraded {
            self.errors.push(SemanticError::from_id(
                DiagnosticId::StaticFactLostConversion,
                SemanticErrorKind::Warning(WarningKind::StaticFactLostConversion),
                span,
            ));
        }
    }

    /// Trigger 2a (`W0075`): record a candidate degradation when a `mut` store
    /// overwrites a bounded or axis-linked plain-integer local with a strictly
    /// weaker or unbounded range.
    pub(super) fn record_mut_store_fact_degradation(
        &mut self,
        target: &HirExpression,
        pre_store_range: Option<&IntRange>,
        pre_store_snap: &RangeSnapshot,
        assigned_range: &IntRange,
        span: Span,
    ) {
        if !self.in_kernel_or_thread_lane() {
            return;
        }
        let HirExpressionKind::Path(def_id) = target.kind else {
            return;
        };
        let Some(binding) = self.lookup_binding(def_id) else {
            return;
        };
        if !binding.mutable || !self.is_plain_integer(binding.ty) {
            return;
        }
        // Inside an `if` branch, compare pre-existing locals against the pre-`if`
        // snapshot so guard-repair clamps (`if n > c { n ← c }`, `if n < 0 { n ← 0 }`)
        // never trigger false positives on their own guard refinements.
        let (before_opt, before_snap) = match self.fact_warnings.if_frames.last() {
            Some(frame) if frame.incoming_bindings.contains(&def_id) => (
                frame.incoming_ranges.facts().get(&def_id),
                &frame.incoming_ranges,
            ),
            _ => (pre_store_range, pre_store_snap),
        };
        let Some(raw_before) = before_opt else {
            return;
        };
        let before = self.strip_carrier_width_bounds(raw_before.clone(), binding.ty);
        if before.is_unbounded() {
            return;
        }
        let after = self.strip_carrier_width_bounds(assigned_range.clone(), binding.ty);
        let after_snap = self.flow.range_flow.snapshot();
        let degraded =
            range_loses_static_fact_with_floor(&before, &after, before_snap, &after_snap, &|d| {
                self.declared_binding_lo(d)
            });
        if degraded {
            self.fact_warnings
                .record_event(def_id, span, range_has_axis(&before));
        }
    }

    /// Trigger 2b (`W0075`): record candidate degradations at an `if` statement
    /// join when a continuing branch mutated a binding and the joined state
    /// weakens or discards its pre-`if` range or axis bound.
    pub(super) fn record_if_join_fact_degradations(
        &mut self,
        incoming_ranges: &RangeSnapshot,
        joined_ranges: &RangeSnapshot,
        mutated_defs: &FxHashSet<DefId>,
        already_recorded: &FxHashSet<DefId>,
        span: Span,
    ) {
        if !self.in_kernel_or_thread_lane() {
            return;
        }
        let mut candidates: Vec<(DefId, IntRange, TypeId)> = Vec::new();
        for (&def_id, raw_before) in incoming_ranges.facts() {
            if !mutated_defs.contains(&def_id) || already_recorded.contains(&def_id) {
                continue;
            }
            let Some(binding) = self.lookup_binding(def_id) else {
                continue;
            };
            if !binding.mutable || !self.is_plain_integer(binding.ty) {
                continue;
            }
            candidates.push((def_id, raw_before.clone(), binding.ty));
        }
        candidates.sort_by_key(|(def_id, _, _)| def_id.0);
        for (def_id, raw_before, ty) in candidates {
            let before = self.strip_carrier_width_bounds(raw_before, ty);
            if before.is_unbounded() {
                continue;
            }
            let after = joined_ranges
                .facts()
                .get(&def_id)
                .map(|r| self.strip_carrier_width_bounds(r.clone(), ty))
                .unwrap_or_default();
            let degraded = range_loses_static_fact_with_floor(
                &before,
                &after,
                incoming_ranges,
                joined_ranges,
                &|d| self.declared_binding_lo(d),
            );
            if degraded {
                self.fact_warnings
                    .record_event(def_id, span, range_has_axis(&before));
            }
        }
    }

    /// Trigger 2c (`W0075`): record a pending degradation when a `when` / `if`
    /// expression merge discards a symbolic axis bound or collapses a bounded
    /// integer branch to unbounded.
    pub(super) fn record_when_merge_fact_degradation(
        &mut self,
        expr_id: HirId,
        then_expr: Option<&HirExpression>,
        else_expr: Option<&HirExpression>,
        then_range: Option<&IntRange>,
        else_range: Option<&IntRange>,
        joined: Option<&IntRange>,
        span: Span,
    ) {
        self.fact_warnings.pending_when.remove(&expr_id);
        if !self.in_kernel_or_thread_lane() {
            return;
        }
        let clean_branch = |expr: Option<&HirExpression>, range: Option<&IntRange>| -> IntRange {
            let Some(range) = range else {
                return IntRange::default();
            };
            let self_def = expr.and_then(|e| match self.peel_value_preserving(e).kind {
                HirExpressionKind::Path(def_id) => Some(def_id),
                _ => None,
            });
            let lo = range
                .lo
                .clone()
                .filter(|ep| endpoint_is_non_self_fact(ep, self_def));
            let ceilings: Vec<Endpoint> = range
                .ceilings()
                .filter(|ep| endpoint_is_non_self_fact(ep, self_def))
                .cloned()
                .collect();
            let mut cleaned = IntRange {
                lo,
                hi: None,
                extra_hi: Vec::new(),
            };
            cleaned.set_ceilings(ceilings);
            let cleaned = cleaned.normalized();
            if let Some(ty) = expr.and_then(|e| self.value_type(e)) {
                self.strip_carrier_width_bounds(cleaned, ty)
            } else {
                cleaned
            }
        };
        let then_clean = clean_branch(then_expr, then_range);
        let else_clean = clean_branch(else_expr, else_range);
        let then_has_axis = range_has_axis(&then_clean);
        let else_has_axis = range_has_axis(&else_clean);
        let joined_has_axis = joined.is_some_and(range_has_axis);
        let lost_axis = (then_has_axis || else_has_axis) && !joined_has_axis;

        let branch_has_fact = !then_clean.is_unbounded() || !else_clean.is_unbounded();
        let joined_unbounded = joined.is_none_or(IntRange::is_unbounded);
        let collapsed_to_unbounded = branch_has_fact && joined_unbounded;

        if lost_axis || collapsed_to_unbounded {
            self.fact_warnings.pending_when.insert(
                expr_id,
                PendingWhenDegradation {
                    span,
                    had_axis_bound: lost_axis,
                },
            );
        }
    }

    /// Attach a pending `when` merge degradation to the binding receiving it.
    pub(super) fn promote_pending_when_degradation(&mut self, def_id: DefId, init: &HirExpression) {
        let peeled = self.peel_value_preserving(init);
        if let Some(pending) = self.fact_warnings.pending_when.remove(&peeled.id) {
            self.fact_warnings
                .record_event(def_id, pending.span, pending.had_axis_bound);
        }
    }

    /// Clear any pending `when` degradations from a previous body and emit
    /// `W0075` for every recorded event in `body` that satisfies the noise guard.
    pub(super) fn flush_static_fact_degradations(&mut self, body: &HirBlock) {
        if self.fact_warnings.events.is_empty() && self.fact_warnings.pending_when.is_empty() {
            return;
        }
        let events = std::mem::take(&mut self.fact_warnings.events);
        let pending_when = std::mem::take(&mut self.fact_warnings.pending_when);
        let mut reads = FactSensitiveReadCollector::default();
        walk_block(&mut reads, body);
        for event in events {
            if event.had_axis_bound || reads.defs.contains(&event.def_id) {
                self.errors.push(SemanticError::from_id(
                    DiagnosticId::StaticFactDegradedLocal,
                    SemanticErrorKind::Warning(WarningKind::StaticFactDegradedLocal),
                    event.span,
                ));
            }
        }
        for (expr_id, pending) in pending_when {
            if pending.had_axis_bound || reads.exprs.contains(&expr_id) {
                self.errors.push(SemanticError::from_id(
                    DiagnosticId::StaticFactDegradedLocal,
                    SemanticErrorKind::Warning(WarningKind::StaticFactDegradedLocal),
                    pending.span,
                ));
            }
        }
    }
}
