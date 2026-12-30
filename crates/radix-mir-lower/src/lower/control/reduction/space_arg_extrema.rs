//! Recover a typed point from the winning positions of a whole-space arg-extremum.

use super::*;
use crate::lower::space::SpaceLoweringDescriptor;

impl FunctionBuilder<'_> {
    /// Decode the saved axis positions only after a winner is known. Ties and
    /// floating-point ordering are decided by the shared reduction bucket.
    pub(super) fn finish_space_arg_extremum(
        &mut self,
        domain: &SpaceLoweringDescriptor,
        bucket: &ReductionBucket,
        point_ty: MirType,
        result_ty: MirType,
        identity: Option<MirOperand>,
        known_nonempty: bool,
        span: Span,
    ) -> Option<MirOperand> {
        if known_nonempty && identity.is_none() {
            return self.construct_space_winner(domain, bucket, point_ty, span);
        }
        let destination = self.push_temp(result_ty, span);
        let seen = self.fresh_block(span);
        let empty = self.fresh_block(span);
        let join = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: MirOperand::Temp(bucket.seen), then_block: seen, else_block: empty },
            span,
        );
        self.switch_to(seen);
        let point = self.construct_space_winner(domain, bucket, point_ty, span)?;
        let point = if matches!(self.types.get(result_ty.semantic_id()), Type::Option(_)) {
            self.assign_temp(MirValueKind::Option(MirOptionOp::Some(point)), result_ty, span)
        } else {
            point
        };
        self.assign(MirPlace::temp(destination), point, result_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(empty);
        self.assign(
            MirPlace::temp(destination),
            identity.unwrap_or(MirOperand::Constant(MirConstant::Nil)),
            result_ty,
            span,
        );
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        Some(MirOperand::Temp(destination))
    }

    fn construct_space_winner(
        &mut self,
        domain: &SpaceLoweringDescriptor,
        bucket: &ReductionBucket,
        point_ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        if bucket.coordinates.len() != domain.rank() {
            self.errors
                .push(MirError::validation(span, "space arg-extremum coordinate arity"));
            return None;
        }
        self.emit_space_axis_uniqueness_checks(&domain.spec.axes, span)?;
        let mut fields = Vec::with_capacity(domain.rank());
        for (index, axis) in domain.spec.axes.iter().enumerate() {
            let extent = i64::try_from(domain.extents()[index]).ok()?;
            let value =
                self.lower_space_axis_nested_at(axis, MirOperand::Temp(bucket.coordinates[index]), extent, span)?;
            fields.push(MirAggregateItem::Operand(value));
        }
        Some(self.construct_temp(MirAggregateKind::Point, MirAggregateFields::Ordered(fields), point_ty, span))
    }
}
