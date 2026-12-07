//! A dynamic grouped reduction puts the per-key partials in one tensor, adding
//! a final fixed-width axis. Its output shape remains the authored key shape.
use super::{
    FunctionBuilder, IndexExpr, IndexId, MirAggregateFields, MirAggregateKind, MirBinOp, MirConstant, MirLocalId,
    MirOperand, MirPlace, MirTerminatorKind, MirType, Primitive, Span, Type, int, shape_axes, source_slot,
};
use crate::lower::MirError;
use radix_mir::{MirCollectionOp, MirIntrinsic, abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP};

pub(in crate::lower) struct DynamicPartials {
    scratch: MirOperand,
    output: MirOperand,
    groups: Vec<MirOperand>,
    bounds: Vec<MirOperand>,
    ty: MirType,
    op: MirBinOp,
}

impl DynamicPartials {
    #[allow(
        clippy::too_many_arguments,
        reason = "existing output, scratch element and both shape witnesses"
    )]
    pub(in crate::lower) fn new(
        builder: &mut FunctionBuilder<'_>,
        result: MirType,
        ty: MirType,
        output: MirOperand,
        groups: Vec<MirOperand>,
        bounds: Vec<MirOperand>,
        initial: MirConstant,
        op: MirBinOp,
        span: Span,
    ) -> Option<Self> {
        let Type::Tensor(_, shape) = builder.normalized_type(result.semantic_id()) else {
            return None;
        };
        let axes = shape_axes(builder.types, *shape);
        let scratch = (0..builder.types.index_count()).rev().find_map(|index| {
            let id = IndexId(u32::try_from(index).ok()?);
            let IndexExpr::Tuple(dims) = builder.types.get_index(id) else { return None };
            let (width, prefix) = dims.split_last()?;
            (prefix == axes && matches!(builder.types.get_index(*width), IndexExpr::Literal(value) if *value == u64::from(GRID_REDUCE_WORKGROUP)))
                .then(|| builder.types.find_equal(&Type::Tensor(ty.semantic_id(), id))).flatten()
        });
        let Some(scratch_ty) = scratch.map(MirType::semantic) else {
            builder
                .errors
                .push(MirError::missing_type(span, "ordered reduction scratch tensor"));
            return None;
        };
        let mut dims = groups.clone();
        dims.push(int(GRID_REDUCE_WORKGROUP));
        let dims = builder.scan_index_list(dims, span)?;
        let seed = builder.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            scratch_ty,
            span,
        );
        let scratch = builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![seed, MirOperand::Constant(initial), dims],
            scratch_ty,
            span,
        );
        Some(Self { scratch, output, groups, bounds, ty, op })
    }

    pub(in crate::lower) fn fold(
        &self,
        builder: &mut FunctionBuilder<'_>,
        mut key: Vec<MirOperand>,
        coords: &[MirLocalId],
        integer: MirType,
        value: MirOperand,
        span: Span,
    ) {
        key.push(source_slot(builder, coords, &self.bounds, integer, span));
        if let Some(index) = builder.scan_index_list(key, span) {
            let previous = self.read(builder, index.clone(), span);
            let next = builder.binary_temp(self.op, previous, value, self.ty, span);
            Self::write(builder, self.scratch.clone(), index, next, span);
        }
    }

    fn read(&self, builder: &mut FunctionBuilder<'_>, index: MirOperand, span: Span) -> MirOperand {
        builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![self.scratch.clone(), index],
            self.ty,
            span,
        )
    }

    fn write(builder: &mut FunctionBuilder<'_>, tensor: MirOperand, index: MirOperand, value: MirOperand, span: Span) {
        let vacuum = MirType::semantic(builder.types.primitive(Primitive::Void));
        builder.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![tensor, index, value],
            vacuum,
            span,
        );
    }

    pub(in crate::lower) fn finish(&self, builder: &mut FunctionBuilder<'_>, span: Span) -> Option<()> {
        let integer = MirType::semantic(builder.types.primitive(Primitive::Int));
        let mut count = int(1);
        for bound in &self.groups {
            count = builder.binary_temp(MirBinOp::Mul, count, bound.clone(), integer, span);
        }
        ascending(builder, count, integer, span, |builder, mut ordinal| {
            let mut key = Vec::with_capacity(self.groups.len());
            for bound in self.groups.iter().rev() {
                key.push(builder.binary_temp(MirBinOp::Mod, ordinal.clone(), bound.clone(), integer, span));
                ordinal = builder.binary_temp(MirBinOp::Div, ordinal, bound.clone(), integer, span);
            }
            key.reverse();
            let mut stride = GRID_REDUCE_WORKGROUP / 2;
            while stride != 0 {
                ascending(builder, int(stride), integer, span, |builder, slot| {
                    let mate = builder.binary_temp(MirBinOp::Add, slot.clone(), int(stride), integer, span);
                    let indices = |builder: &mut FunctionBuilder<'_>, slot| {
                        let mut coords = key.clone();
                        coords.push(slot);
                        builder.scan_index_list(coords, span)
                    };
                    let left = indices(builder, slot)?;
                    let right = indices(builder, mate)?;
                    let a = self.read(builder, left.clone(), span);
                    let b = self.read(builder, right, span);
                    let pair = builder.binary_temp(self.op, a, b, self.ty, span);
                    Self::write(builder, self.scratch.clone(), left, pair, span);
                    Some(())
                })?;
                stride /= 2;
            }
            let output_index = builder.scan_index_list(key.clone(), span)?;
            key.push(int(0));
            let first = builder.scan_index_list(key, span)?;
            let result = self.read(builder, first, span);
            Self::write(builder, self.output.clone(), output_index, result, span);
            Some(())
        })
    }
}

fn ascending(
    builder: &mut FunctionBuilder<'_>,
    limit: MirOperand,
    integer: MirType,
    span: Span,
    body: impl FnOnce(&mut FunctionBuilder<'_>, MirOperand) -> Option<()>,
) -> Option<()> {
    let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
    let cursor = builder.push_temp(integer, span);
    let head = builder.fresh_block(span);
    let step = builder.fresh_block(span);
    let done = builder.fresh_block(span);
    builder.assign(MirPlace::temp(cursor), int(0), integer, span);
    builder.terminate_current(MirTerminatorKind::Goto(head), span);
    builder.switch_to(head);
    let at = MirOperand::Temp(cursor);
    let more = builder.binary_temp(MirBinOp::Lt, at.clone(), limit, boolean, span);
    builder.terminate_current(
        MirTerminatorKind::Branch { condition: more, then_block: step, else_block: done },
        span,
    );
    builder.switch_to(step);
    body(builder, at.clone())?;
    let next = builder.binary_temp(MirBinOp::Add, at, int(1), integer, span);
    builder.assign(MirPlace::temp(cursor), next, integer, span);
    builder.terminate_current(MirTerminatorKind::Goto(head), span);
    builder.switch_to(done);
    Some(())
}
