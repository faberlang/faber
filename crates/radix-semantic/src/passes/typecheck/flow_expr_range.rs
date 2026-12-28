//! Flow-refined constant interval retention for expression `HirId`s.
//!
//! Records per-expression finite constant bounds in `store_state.flow_expr_ranges`
//! (merged into `ShapeObligationTable.exact_host_exprs` at finalization) without
//! altering `exact_host_exprs` during traversal or changing typecheck width inference.

use super::super::ops::IntFamily;
use super::super::*;
use radix_types::Magnus;
use radix_types::numeric_range::ExactRange;

/// Compute the exact mathematical output interval for supported exact integer binary
/// operations over closed `i128` operand intervals.
///
/// Uses checked `i128` arithmetic and fails closed (`None`) on empty bounds, overflow,
/// unsupported operators, or divisors not proven strictly positive (`r_lo >= 1`).
/// For positive divisors, Rust's `checked_div_euclid` equals Faber's floored division
/// and floored remainder always lies in `[0, r_hi - 1]`.
pub(super) fn eval_binary_i128_interval(
    op: HirBinOp,
    l_lo: i128,
    l_hi: i128,
    r_lo: i128,
    r_hi: i128,
) -> Option<(i128, i128)> {
    if l_lo > l_hi || r_lo > r_hi {
        return None;
    }
    match op {
        HirBinOp::Add => Some((l_lo.checked_add(r_lo)?, l_hi.checked_add(r_hi)?)),
        HirBinOp::Sub => Some((l_lo.checked_sub(r_hi)?, l_hi.checked_sub(r_lo)?)),
        HirBinOp::Mul => {
            let corners = [
                l_lo.checked_mul(r_lo)?,
                l_lo.checked_mul(r_hi)?,
                l_hi.checked_mul(r_lo)?,
                l_hi.checked_mul(r_hi)?,
            ];
            Some((*corners.iter().min()?, *corners.iter().max()?))
        }
        HirBinOp::Div => {
            if r_lo < 1 {
                return None;
            }
            let corners = [
                l_lo.checked_div_euclid(r_lo)?,
                l_lo.checked_div_euclid(r_hi)?,
                l_hi.checked_div_euclid(r_lo)?,
                l_hi.checked_div_euclid(r_hi)?,
            ];
            Some((*corners.iter().min()?, *corners.iter().max()?))
        }
        HirBinOp::Mod => {
            if r_lo < 1 {
                return None;
            }
            Some((0, r_hi.checked_sub(1)?))
        }
        _ => None,
    }
}

fn tighten_i128(
    lo: &mut Option<i128>,
    hi: &mut Option<i128>,
    c_lo: Option<i128>,
    c_hi: Option<i128>,
) {
    if let Some(bound) = c_lo {
        *lo = Some((*lo).map_or(bound, |cur| cur.max(bound)));
    }
    if let Some(bound) = c_hi {
        *hi = Some((*hi).map_or(bound, |cur| cur.min(bound)));
    }
}

fn flow_const_bounds(range: &super::super::flow_range::IntRange) -> (Option<i128>, Option<i128>) {
    let flow_lo = super::super::flow_range_produce::lo_const(range);
    let flow_hi = range
        .ceilings()
        .filter_map(|endpoint| match endpoint.key {
            super::super::flow_range::BoundKey::Const(value) => Some(value),
            _ => None,
        })
        .min();
    (flow_lo, flow_hi)
}

fn is_flow_propagated_binop(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
    )
}

impl TypeChecker<'_> {
    /// Record flow-refined constant integer bounds for `expr.id` without altering
    /// `exact_host_exprs` or typechecking width inference.
    ///
    /// Intersects normalized finite constant endpoints from `range_of_expr` (and, for
    /// exact non-decimal `Add`/`Sub`/`Mul`/`Div`/`Mod`, bounds propagated from operand
    /// intervals) with the declared integer type's finite `[min, max]` bounds, failing
    /// closed on empty/contradictory intervals, value-changing policies, or unbounded
    /// (`inf`) widths. Keyed strictly by per-read expression `HirId` (never `DefId`)
    /// so mutable bindings refined inside guards stay sound and never leak past
    /// mutations or out of branches.
    pub(super) fn record_flow_expr_range(&mut self, expr: &mut HirExpression, synthesized: TypeId) {
        let resolved_ty = self.resolve_inferred_type(synthesized);
        if !self.is_integer(resolved_ty) {
            return;
        }
        let Some(shape) = self.numeric_shape(resolved_ty) else {
            return;
        };
        let Some(width) = shape.width.filter(|w| !w.is_decimal()) else {
            return;
        };
        let Some((decl_lo, decl_hi)) = width.integer_bounds_magnus() else {
            return;
        };
        // Never record flow bounds for wrapping/saturating binary arithmetic, even
        // when the binary node itself widens onto a plain carrier type.
        if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
            && is_flow_propagated_binop(*op)
            && (shape.family != IntFamily::Plain
                || !self.is_plain_flow_operand(lhs)
                || !self.is_plain_flow_operand(rhs))
        {
            return;
        }
        // `finish_expr_check` has not annotated `expr.ty` yet so `expr.id` is still
        // the authored node (before implicit store conversions wrap it).
        let saved_ty = expr.ty.replace(resolved_ty);
        let range = self.range_of_expr(expr);
        expr.ty = saved_ty;
        let (flow_lo, flow_hi) = flow_const_bounds(&range);
        let mut lo_opt = flow_lo.map(Magnus::from_i128);
        let mut hi_opt = flow_hi.map(Magnus::from_i128);
        if let Some((bin_lo, bin_hi)) =
            self.binary_flow_expr_range(expr, shape.family, &decl_lo, &decl_hi)
        {
            lo_opt = Some(lo_opt.map_or(bin_lo.clone(), |cur| cur.max(bin_lo)));
            hi_opt = Some(hi_opt.map_or(bin_hi.clone(), |cur| cur.min(bin_hi)));
        }
        if lo_opt.is_none() && hi_opt.is_none() {
            return;
        }
        let lo = match lo_opt {
            Some(bound) if bound > decl_lo => bound,
            _ => decl_lo.clone(),
        };
        let hi = match hi_opt {
            Some(bound) if bound < decl_hi => bound,
            _ => decl_hi.clone(),
        };
        // Fail closed on contradictory/empty intervals (e.g. unreachable branches).
        if lo > hi {
            return;
        }
        let is_tighter = lo > decl_lo || hi < decl_hi;
        let is_ranged_cell = matches!(expr.kind, HirExpressionKind::Path(_))
            && self.declared_cell_bounds(resolved_ty).is_some();
        if is_tighter || is_ranged_cell {
            self.store_state
                .flow_expr_ranges
                .insert(expr.id, ExactRange { lo, hi });
        }
    }

    fn binary_flow_expr_range(
        &self,
        expr: &HirExpression,
        family: IntFamily,
        decl_lo: &Magnus,
        decl_hi: &Magnus,
    ) -> Option<(Magnus, Magnus)> {
        if family != IntFamily::Plain {
            return None;
        }
        let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
            return None;
        };
        if !is_flow_propagated_binop(*op) {
            return None;
        }
        let (l_lo, l_hi) = self.flow_operand_i128_bounds(lhs)?;
        let (r_lo, r_hi) = self.flow_operand_i128_bounds(rhs)?;
        let (res_lo, res_hi) = eval_binary_i128_interval(*op, l_lo, l_hi, r_lo, r_hi)?;
        let res_lo = Magnus::from_i128(res_lo);
        let res_hi = Magnus::from_i128(res_hi);
        // Device arithmetic can keep a narrow operand width instead of widening like host
        // arithmetic; fail closed if the mathematical result could exceed declared bounds.
        if self.body.posture.is_device_function() && (res_lo < *decl_lo || res_hi > *decl_hi) {
            return None;
        }
        Some((res_lo, res_hi))
    }

    fn flow_operand_i128_bounds(&self, mut expr: &HirExpression) -> Option<(i128, i128)> {
        let mut lo: Option<i128> = None;
        let mut hi: Option<i128> = None;
        loop {
            let ty = self.resolve_inferred_type(expr.ty?);
            if !self.is_integer(ty) {
                return None;
            }
            let shape = self.numeric_shape(ty)?;
            if shape.family != IntFamily::Plain {
                return None;
            }
            let width = shape.width.filter(|w| !w.is_decimal())?;
            if let Some((decl_lo, decl_hi)) = width.integer_bounds_magnus() {
                tighten_i128(&mut lo, &mut hi, decl_lo.to_i128(), decl_hi.to_i128());
            }
            if let Some(cell) = self.declared_cell_bounds(ty) {
                let (c_lo, c_hi) = flow_const_bounds(&cell);
                tighten_i128(&mut lo, &mut hi, c_lo, c_hi);
            }
            if let Some(range) = self.store_state.flow_expr_ranges.get(&expr.id) {
                if range.lo > range.hi {
                    return None;
                }
                tighten_i128(&mut lo, &mut hi, range.lo.to_i128(), range.hi.to_i128());
            }
            if let Some(range) = self.store_state.exact_host_exprs.get(&expr.id) {
                if range.lo > range.hi {
                    return None;
                }
                tighten_i128(&mut lo, &mut hi, range.lo.to_i128(), range.hi.to_i128());
            }
            if let HirExpressionKind::Path(def) = expr.kind
                && let Some(range) = self.store_state.exact_host_locals.get(&def)
            {
                if range.lo > range.hi {
                    return None;
                }
                tighten_i128(&mut lo, &mut hi, range.lo.to_i128(), range.hi.to_i128());
            }
            let (f_lo, f_hi) = flow_const_bounds(&self.range_of_expr(expr));
            tighten_i128(&mut lo, &mut hi, f_lo, f_hi);
            match &expr.kind {
                HirExpressionKind::Widen { operand, .. } => expr = operand,
                HirExpressionKind::Conversion {
                    source,
                    target: HirConversionTarget::Type(slot),
                    params,
                    recovery: None,
                    route: None,
                    implicit: Some(_),
                    ..
                } if params.is_empty() && self.is_plain_integer_slot(*slot) => expr = source,
                _ => break,
            }
        }
        let (lo, hi) = (lo?, hi?);
        (lo <= hi).then_some((lo, hi))
    }

    fn is_plain_flow_operand(&self, mut expr: &HirExpression) -> bool {
        loop {
            let Some(ty) = expr.ty.map(|ty| self.resolve_inferred_type(ty)) else {
                return false;
            };
            if !self.is_plain_integer_slot(ty) {
                return false;
            }
            match &expr.kind {
                HirExpressionKind::Widen { operand, .. } => expr = operand,
                HirExpressionKind::Conversion {
                    source,
                    target: HirConversionTarget::Type(slot),
                    params,
                    recovery: None,
                    route: None,
                    implicit: Some(_),
                    ..
                } if params.is_empty() && self.is_plain_integer_slot(*slot) => expr = source,
                _ => return true,
            }
        }
    }

    fn is_plain_integer_slot(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        self.is_integer(resolved)
            && self.numeric_shape(resolved).is_some_and(|shape| {
                shape.family == IntFamily::Plain && shape.width.is_some_and(|w| !w.is_decimal())
            })
    }

    /// Preserve the source integer interval across value-preserving plain/ranged
    /// integer conversions without `via` hints or custom conversion functions.
    ///
    /// A `⊥` fallback is joined via `hull` so the recovery result is never
    /// overwritten by the success-path bounds.
    pub(in crate::passes::typecheck) fn integer_conversion_range(
        &self,
        slot_ty: TypeId,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        params: &[Symbol],
        is_builtin_route: bool,
    ) -> Option<super::super::flow_range::IntRange> {
        if !is_builtin_route
            || !params.is_empty()
            || !self.is_value_preserving_integer_target(slot_ty)
            || !self.is_integer_expr(source)
        {
            return None;
        }
        let success = self.range_of_expr(source);
        Some(recovery.map_or_else(
            || success.clone(),
            |fallback| {
                success
                    .hull(&self.range_of_expr(fallback))
                    .unwrap_or_default()
            },
        ))
    }

    /// Declared finite or symbolic integer bounds for a conversion destination slot.
    pub(in crate::passes::typecheck) fn integer_slot_range(
        &self,
        slot_ty: TypeId,
    ) -> Option<super::super::flow_range::IntRange> {
        if let Some(cell) = self.declared_cell_bounds(slot_ty) {
            return Some(cell);
        }
        let width = self.plain_int_width(slot_ty)?;
        let (lo, hi) = ExactRange::from_width(width)?.to_int_range()?;
        Some(super::super::flow_range::IntRange {
            lo: super::super::flow_range_produce::finite(lo).map(|value| {
                super::super::flow_range::Endpoint::new(
                    super::super::flow_range::BoundKey::Const(value),
                    false,
                )
            }),
            hi: super::super::flow_range_produce::finite(hi).map(|value| {
                super::super::flow_range::Endpoint::new(
                    super::super::flow_range::BoundKey::Const(value),
                    false,
                )
            }),
            extra_hi: Vec::new(),
        })
    }

    /// Combine symbolic conversion bounds with destination slot bounds using the same
    /// endpoint-selection policy as `range_of_expr` so `x ↤ e` matches `x ← e ↦ T`.
    pub(in crate::passes::typecheck) fn integer_conversion_assign_range(
        &self,
        slot_ty: TypeId,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
        params: &[Symbol],
        is_builtin_route: bool,
    ) -> super::super::flow_range::IntRange {
        let symbolic = self
            .integer_conversion_range(slot_ty, source, recovery, params, is_builtin_route)
            .unwrap_or_default();
        let absolute = self.integer_slot_range(slot_ty).unwrap_or_default();
        super::super::flow_range::IntRange {
            lo: super::super::flow_range_produce::pick_lower(
                symbolic.lo.into_iter().chain(absolute.lo),
            ),
            hi: super::super::flow_range_produce::pick_upper(
                symbolic.hi.into_iter().chain(absolute.hi),
            ),
            extra_hi: symbolic.extra_hi,
        }
        .normalized()
    }
}
