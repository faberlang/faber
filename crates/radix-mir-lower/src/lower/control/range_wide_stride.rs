//! Wide positive stride helpers for ascending range walks.
//!
//! When an authored range stride is wider than the counter carrier (for example
//! `signed[128]` or `u128` stepping a `signed` walk), comparing the stride
//! against the loop distance in the stride's own carrier prevents a spurious
//! narrowing trap before the first admitted visit.

use super::range_loop::RangeFacts;
use super::{
    FunctionBuilder, HirExpression, HirRangeKind, MirBinOp, MirBlockId, MirConstant, MirLocalDecl, MirLocalId,
    MirOperand, MirPlace, MirTerminatorKind, MirType, Primitive, Span, Type,
};

impl FunctionBuilder<'_> {
    /// Whether an ascending walk's constant endpoints are strictly closer than
    /// the counter carrier's inclusive maximum, so clamping an oversized wide
    /// stride to `carrier_max` preserves the exact visit count without trapping.
    pub(super) fn ascending_wide_distance_fits_narrow(
        &self,
        start: &HirExpression,
        end: &HirExpression,
        index_ty: MirType,
    ) -> bool {
        let Some(start_val) = radix_semantic_core::passes::const_int_value(start) else {
            return false;
        };
        let Some(end_val) = radix_semantic_core::passes::const_int_value(end) else {
            return false;
        };
        let Some((_, carrier_max)) = self.range_carrier_edges(index_ty) else {
            return false;
        };
        let max_val = match carrier_max {
            MirConstant::Int(max) => i128::from(max),
            MirConstant::UInt(max) => i128::from(max),
            _ => return false,
        };
        end_val
            .checked_sub(start_val)
            .is_some_and(|distance| distance < max_val)
    }

    /// Shift a signed narrow integer into an unsigned wide carrier by adding
    /// `2^(w-1)` without triggering a signed-to-unsigned trap on negatives.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_bias_signed_to_wide_unsigned(
        &mut self,
        value: MirLocalId,
        index_ty: MirType,
        step_ty: MirType,
        carrier_max: MirConstant,
        bias_wide: MirOperand,
        bivalens: MirType,
        span: Span,
    ) -> MirOperand {
        let out = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: out, name: None, ty: step_ty, mutable: true, span });
        let is_neg = self.binary_temp(
            MirBinOp::Lt,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(MirConstant::Int(0)),
            bivalens,
            span,
        );
        let neg_bb = self.fresh_block(span);
        let pos_bb = self.fresh_block(span);
        let join_bb = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: is_neg, then_block: neg_bb, else_block: pos_bb },
            span,
        );
        self.switch_to(neg_bb);
        let plus_max = self.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(value)),
            MirOperand::Constant(carrier_max),
            index_ty,
            span,
        );
        let shifted = self.binary_temp(
            MirBinOp::Add,
            plus_max,
            MirOperand::Constant(MirConstant::Int(1)),
            index_ty,
            span,
        );
        let converted = self.convert_operand_to(shifted, index_ty, step_ty.semantic_id(), span);
        self.assign(MirPlace::local(out), converted, step_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_bb), span);
        self.switch_to(pos_bb);
        let wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(value)), index_ty, step_ty.semantic_id(), span);
        let biased = self.binary_temp(MirBinOp::Add, wide, bias_wide, step_ty, span);
        self.assign(MirPlace::local(out), biased, step_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_bb), span);
        self.switch_to(join_bb);
        MirOperand::Place(MirPlace::local(out))
    }

    /// Retain a wide ascending stride in its authored carrier unless constant
    /// endpoints prove the distance is strictly below `carrier_max`.
    pub(super) fn ascending_wide_step_ty(
        &self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        descending: bool,
        index_ty: MirType,
    ) -> MirType {
        if descending || self.ascending_wide_distance_fits_narrow(start, end, index_ty) {
            return index_ty;
        }
        step.and_then(|step| step.ty)
            .filter(|&ty| self.wide_range_bound_narrows(ty, index_ty))
            .map_or(index_ty, MirType::semantic)
    }

    /// Return the inclusive maximum of `index_ty` when `step_ty` is unsigned
    /// and `index_ty` is signed, so endpoints can be biased into `step_ty`.
    pub(super) fn wide_unsigned_over_signed_max(&self, step_ty: MirType, index_ty: MirType) -> Option<MirConstant> {
        let step_is_unsigned = matches!(
            self.types.get(self.types.peel_access_marker(step_ty.semantic_id()).1),
            Type::SizedNumeric(Primitive::Int, width) if width.is_unsigned_int()
        );
        if !step_is_unsigned {
            return None;
        }
        match self.range_carrier_edges(index_ty) {
            Some((_, max @ MirConstant::Int(_))) => Some(max),
            _ => None,
        }
    }

    /// Compute the `2^(w-1)` bias used to shift signed `index_ty` values into
    /// unsigned wide `step_ty`.
    fn wide_unsigned_bias(&mut self, index_ty: MirType, step_ty: MirType, max: MirConstant, span: Span) -> MirOperand {
        let one_wide = self.convert_operand_to(
            MirOperand::Constant(MirConstant::Int(1)),
            MirType::semantic(self.types.primitive(Primitive::Int)),
            step_ty.semantic_id(),
            span,
        );
        let max_wide = self.convert_operand_to(MirOperand::Constant(max), index_ty, step_ty.semantic_id(), span);
        self.binary_temp(MirBinOp::Add, max_wide, one_wide, step_ty, span)
    }

    /// Widen `lhs` and `rhs` from `index_ty` into `step_ty`, biasing signed
    /// narrow values by `2^(w-1)` when `step_ty` is unsigned.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn widen_range_pair(
        &mut self,
        lhs: MirLocalId,
        rhs: MirLocalId,
        index_ty: MirType,
        step_ty: MirType,
        carrier_max: Option<MirConstant>,
        bivalens: MirType,
        span: Span,
    ) -> (MirOperand, MirOperand) {
        if let Some(max) = carrier_max {
            let bias_wide = self.wide_unsigned_bias(index_ty, step_ty, max.clone(), span);
            let lhs_biased = self.lower_bias_signed_to_wide_unsigned(
                lhs,
                index_ty,
                step_ty,
                max.clone(),
                bias_wide.clone(),
                bivalens,
                span,
            );
            let rhs_biased =
                self.lower_bias_signed_to_wide_unsigned(rhs, index_ty, step_ty, max, bias_wide, bivalens, span);
            return (lhs_biased, rhs_biased);
        }
        let lhs_wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(lhs)), index_ty, step_ty.semantic_id(), span);
        let rhs_wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(rhs)), index_ty, step_ty.semantic_id(), span);
        (lhs_wide, rhs_wide)
    }

    /// Advance an ascending range whose positive `step` remains in its wider
    /// authored carrier `step_ty`, mirroring `lower_countdown_advance`.
    ///
    /// Computes `remaining = end - index` in `step_ty` (biasing signed narrow
    /// endpoints by `2^(w-1)` when `step_ty` is unsigned) and exits before
    /// advancing when `step > remaining` (inclusive) or `step >= remaining`
    /// (exclusive). Otherwise `index + step` is guaranteed to lie within the
    /// admitted range and therefore fits `index_ty` without trapping.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_ascending_wide_advance(
        &mut self,
        end: MirLocalId,
        index: MirLocalId,
        step: MirLocalId,
        step_ty: MirType,
        kind: HirRangeKind,
        body: MirBlockId,
        exit: MirBlockId,
        bivalens: MirType,
        index_ty: MirType,
        span: Span,
    ) {
        let past_op = match kind {
            HirRangeKind::Inclusive => MirBinOp::Gt,
            HirRangeKind::Exclusive => MirBinOp::GtEq,
        };
        if let Some(carrier_max) = self.wide_unsigned_over_signed_max(step_ty, index_ty) {
            let bias_wide = self.wide_unsigned_bias(index_ty, step_ty, carrier_max.clone(), span);
            let idx_biased = self.lower_bias_signed_to_wide_unsigned(
                index,
                index_ty,
                step_ty,
                carrier_max.clone(),
                bias_wide.clone(),
                bivalens,
                span,
            );
            let end_biased = self.lower_bias_signed_to_wide_unsigned(
                end,
                index_ty,
                step_ty,
                carrier_max.clone(),
                bias_wide.clone(),
                bivalens,
                span,
            );
            let remaining = self.binary_temp(MirBinOp::Sub, end_biased, idx_biased.clone(), step_ty, span);
            let past = self.binary_temp(past_op, MirOperand::Place(MirPlace::local(step)), remaining, bivalens, span);
            let advance = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: past, then_block: exit, else_block: advance },
                span,
            );
            self.switch_to(advance);
            let next_biased = self.binary_temp(
                MirBinOp::Add,
                idx_biased,
                MirOperand::Place(MirPlace::local(step)),
                step_ty,
                span,
            );
            let is_nonneg = self.binary_temp(MirBinOp::GtEq, next_biased.clone(), bias_wide.clone(), bivalens, span);
            let pos_bb = self.fresh_block(span);
            let neg_bb = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: is_nonneg, then_block: pos_bb, else_block: neg_bb },
                span,
            );
            self.switch_to(pos_bb);
            let shifted_pos = self.binary_temp(MirBinOp::Sub, next_biased.clone(), bias_wide, step_ty, span);
            let next_pos = self.convert_operand_to(shifted_pos, step_ty, index_ty.semantic_id(), span);
            self.assign(MirPlace::local(index), next_pos, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(body), span);
            self.switch_to(neg_bb);
            let narrow = self.convert_operand_to(next_biased, step_ty, index_ty.semantic_id(), span);
            let minus_one =
                self.binary_temp(MirBinOp::Sub, narrow, MirOperand::Constant(MirConstant::Int(1)), index_ty, span);
            let next_neg =
                self.binary_temp(MirBinOp::Sub, minus_one, MirOperand::Constant(carrier_max), index_ty, span);
            self.assign(MirPlace::local(index), next_neg, index_ty, span);
            self.terminate_current(MirTerminatorKind::Goto(body), span);
            return;
        }
        let idx_wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(index)), index_ty, step_ty.semantic_id(), span);
        let end_wide =
            self.convert_operand_to(MirOperand::Place(MirPlace::local(end)), index_ty, step_ty.semantic_id(), span);
        let remaining = self.binary_temp(MirBinOp::Sub, end_wide, idx_wide.clone(), step_ty, span);
        let past = self.binary_temp(past_op, MirOperand::Place(MirPlace::local(step)), remaining, bivalens, span);
        let advance = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: past, then_block: exit, else_block: advance },
            span,
        );
        self.switch_to(advance);
        let next_wide =
            self.binary_temp(MirBinOp::Add, idx_wide, MirOperand::Place(MirPlace::local(step)), step_ty, span);
        let next = self.convert_operand_to(next_wide, step_ty, index_ty.semantic_id(), span);
        self.assign(MirPlace::local(index), next, index_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(body), span);
    }

    /// Narrow an already-validated positive `wide_step` from `source_ty` into
    /// `step_local: index_ty`.
    ///
    /// On ascending walks with known carrier edges, compare `wide_step` against
    /// the loop distance `end - start` in `source_ty` first (mirroring
    /// `lower_countdown_advance`). When the range is empty or `wide_step`
    /// exceeds a distance strictly less than `carrier_max`, store the carrier
    /// maximum so the first admitted visit runs and exits cleanly instead of
    /// trapping on a narrowing conversion. When `end - start >= carrier_max`
    /// (for example `0 … i64::MAX` inclusive or `i64::MIN .. i64::MAX`), fall
    /// through to checked narrowing rather than clamping to a step that could
    /// admit an extra visit at `end`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_wide_range_step_narrow(
        &mut self,
        start: MirLocalId,
        end: MirLocalId,
        wide_step: MirLocalId,
        step_local: MirLocalId,
        source_ty: MirType,
        index_ty: MirType,
        facts: RangeFacts,
        exit: MirBlockId,
        bivalens: MirType,
        step_span: Span,
        span: Span,
    ) -> Option<()> {
        if facts.ascending_walk()
            && let Some((_, carrier_max)) = self.range_carrier_edges(index_ty)
        {
            let bias_max = self.wide_unsigned_over_signed_max(source_ty, index_ty);
            let (start_wide, end_wide) =
                self.widen_range_pair(start, end, index_ty, source_ty, bias_max, bivalens, span);
            let nonempty = self.binary_temp(MirBinOp::Gt, end_wide.clone(), start_wide.clone(), bivalens, span);
            let check_distance = self.fresh_block(span);
            let clamp = self.fresh_block(span);
            let narrow = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: nonempty, then_block: check_distance, else_block: clamp },
                span,
            );
            self.switch_to(check_distance);
            let distance = self.binary_temp(MirBinOp::Sub, end_wide, start_wide, source_ty, span);
            let exceeds = self.binary_temp(
                MirBinOp::Gt,
                MirOperand::Place(MirPlace::local(wide_step)),
                distance.clone(),
                bivalens,
                span,
            );
            let carrier_max_wide = self.convert_operand_to(
                MirOperand::Constant(carrier_max.clone()),
                index_ty,
                source_ty.semantic_id(),
                span,
            );
            let clamp_fits = self.binary_temp(MirBinOp::Lt, distance, carrier_max_wide, bivalens, span);
            let use_clamp = self.binary_temp(MirBinOp::And, exceeds, clamp_fits, bivalens, span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: use_clamp, then_block: clamp, else_block: narrow },
                span,
            );
            self.switch_to(clamp);
            self.assign(
                MirPlace::local(step_local),
                MirOperand::Constant(carrier_max),
                index_ty,
                step_span,
            );
            self.terminate_current(MirTerminatorKind::Goto(exit), span);
            self.switch_to(narrow);
            let value = self.convert_operand_to(
                MirOperand::Place(MirPlace::local(wide_step)),
                source_ty,
                index_ty.semantic_id(),
                step_span,
            );
            if !self.current_is_open() {
                return None;
            }
            self.assign(MirPlace::local(step_local), value, index_ty, step_span);
            self.terminate_current(MirTerminatorKind::Goto(exit), span);
            return Some(());
        }
        let value = self.convert_operand_to(
            MirOperand::Place(MirPlace::local(wide_step)),
            source_ty,
            index_ty.semantic_id(),
            step_span,
        );
        if !self.current_is_open() {
            return None;
        }
        self.assign(MirPlace::local(step_local), value, index_ty, step_span);
        self.terminate_current(MirTerminatorKind::Goto(exit), span);
        Some(())
    }
}
