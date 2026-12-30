//! Wide positive stride helpers for ascending range walks.
//!
//! When an authored range stride is wider than the counter carrier (for example
//! `signed[128]` or `u128` stepping a `signed` walk), comparing the stride
//! against the loop distance in the stride's own carrier prevents a spurious
//! narrowing trap before the first admitted visit.

use super::range_loop::RangeFacts;
use super::{
    FunctionBuilder, MirBinOp, MirBlockId, MirConstant, MirLocalId, MirOperand, MirPlace, MirTerminatorKind, MirType,
    Primitive, Span, Type,
};

impl FunctionBuilder<'_> {
    /// Return the inclusive maximum of `index_ty` when `step_ty` is unsigned
    /// and `index_ty` is signed, so endpoints can be biased into `step_ty`.
    fn wide_unsigned_over_signed_max(&self, step_ty: MirType, index_ty: MirType) -> Option<MirConstant> {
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

    /// Widen `lhs` and `rhs` from `index_ty` into `step_ty`, biasing signed
    /// narrow values by `2^(w-1)` when `step_ty` is unsigned.
    #[allow(clippy::too_many_arguments)]
    fn widen_range_pair(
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
            let one_wide = self.convert_operand_to(
                MirOperand::Constant(MirConstant::Int(1)),
                MirType::semantic(self.types.primitive(Primitive::Int)),
                step_ty.semantic_id(),
                span,
            );
            let max_wide =
                self.convert_operand_to(MirOperand::Constant(max.clone()), index_ty, step_ty.semantic_id(), span);
            let bias_wide = self.binary_temp(MirBinOp::Add, max_wide, one_wide, step_ty, span);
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
