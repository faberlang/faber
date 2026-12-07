//! Serial host reductions preserve the defined fold: row-major terms go to
//! ascending partials by ordinal, then the fixed halving tree combines them.
use super::{
    FunctionBuilder, HirExpression, HirExpressionKind, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirBinOp, MirConstant, MirOperand, MirPlace, MirTerminatorKind, MirType, Primitive, Span, TypeTable,
};
use radix_hir::{HirFilumDirective, HirModule, HirReductionOp, visit::HirVisitor};
use radix_mir::{MirLocalId, MirProjection, abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP};

pub(super) fn ensure_partial_types(hir: &HirModule, types: &mut TypeTable) {
    struct Visitor<'a>(&'a mut TypeTable);
    impl HirVisitor for Visitor<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Reduction {
                    filum: Some(HirFilumDirective::Ordered),
                    op: HirReductionOp::Sum | HirReductionOp::Product,
                    group: None,
                    ..
                }
            ) && let Some(ty) = expr.ty
            {
                self.0.array(ty);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    radix_hir::visit::walk_program(&mut Visitor(types), hir);
}

#[derive(Clone)]
pub(super) struct HostPartials {
    storage: MirPlace,
    bounds: Vec<MirOperand>,
    op: MirBinOp,
    ty: MirType,
}

impl HostPartials {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        identity: MirConstant,
        ty: MirType,
        op: HirReductionOp,
        bounds: Vec<MirOperand>,
        span: Span,
    ) -> Option<Self> {
        let array =
            MirType::semantic(builder.require_array(ty.semantic_id(), span, "ordered reduction partial array")?);
        let seed = builder.push_temp(ty, span);
        builder.assign(MirPlace::temp(seed), MirOperand::Constant(identity), ty, span);
        let partials = builder.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(
                (0..GRID_REDUCE_WORKGROUP)
                    .map(|_| MirAggregateItem::Operand(MirOperand::Temp(seed)))
                    .collect(),
            ),
            array,
            span,
        );
        Some(Self {
            storage: builder.materialize_operand_place(partials, array, span),
            bounds,
            op: if op == HirReductionOp::Sum {
                MirBinOp::Add
            } else {
                MirBinOp::Mul
            },
            ty,
        })
    }

    fn at(&self, index: MirOperand) -> MirPlace {
        let mut place = self.storage.clone();
        place.projections.push(MirProjection::ProvenIndex(index));
        place
    }

    pub(super) fn fold(
        &self,
        builder: &mut FunctionBuilder<'_>,
        coordinates: &[MirLocalId],
        coordinate_ty: MirType,
        value: MirOperand,
        span: Span,
    ) {
        // Reduce the row-major ordinal modulo P as we construct it; this also
        // keeps the indexing independent of whether a filtered term contributed.
        let integer = MirType::semantic(builder.types.primitive(Primitive::Int));
        let mut slot = int(0);
        for (coord, bound) in coordinates.iter().zip(&self.bounds) {
            let bound = builder.binary_temp(MirBinOp::Mod, bound.clone(), int(GRID_REDUCE_WORKGROUP), integer, span);
            let coordinate = MirOperand::Place(MirPlace::local(*coord));
            let coordinate =
                builder.binary_temp(MirBinOp::Mod, coordinate, int(GRID_REDUCE_WORKGROUP), coordinate_ty, span);
            let extended = builder.binary_temp(MirBinOp::Mul, slot, bound, integer, span);
            let ordinal = builder.binary_temp(MirBinOp::Add, extended, coordinate, integer, span);
            slot = builder.binary_temp(MirBinOp::Mod, ordinal, int(GRID_REDUCE_WORKGROUP), integer, span);
        }
        let place = self.at(slot);
        let combined = builder.binary_temp(self.op, MirOperand::Place(place.clone()), value, self.ty, span);
        builder.assign(place, combined, self.ty, span);
    }

    pub(super) fn finish(&self, builder: &mut FunctionBuilder<'_>, span: Span) -> MirOperand {
        let integer = MirType::semantic(builder.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(builder.types.primitive(Primitive::Bool));
        let index = builder.push_temp(integer, span);
        let mut stride = GRID_REDUCE_WORKGROUP / 2;
        while stride != 0 {
            let head = builder.fresh_block(span);
            let combine = builder.fresh_block(span);
            let after = builder.fresh_block(span);
            builder.assign(MirPlace::temp(index), int(0), integer, span);
            builder.terminate_current(MirTerminatorKind::Goto(head), span);
            builder.switch_to(head);
            let more = builder.binary_temp(MirBinOp::Lt, MirOperand::Temp(index), int(stride), boolean, span);
            builder.terminate_current(
                MirTerminatorKind::Branch { condition: more, then_block: combine, else_block: after },
                span,
            );
            builder.switch_to(combine);
            let mate = builder.binary_temp(MirBinOp::Add, MirOperand::Temp(index), int(stride), integer, span);
            let left = self.at(MirOperand::Temp(index));
            let pair = builder.binary_temp(
                self.op,
                MirOperand::Place(left.clone()),
                MirOperand::Place(self.at(mate)),
                self.ty,
                span,
            );
            builder.assign(left, pair, self.ty, span);
            let next = builder.binary_temp(MirBinOp::Add, MirOperand::Temp(index), int(1), integer, span);
            builder.assign(MirPlace::temp(index), next, integer, span);
            builder.terminate_current(MirTerminatorKind::Goto(head), span);
            builder.switch_to(after);
            stride /= 2;
        }
        MirOperand::Place(self.at(int(0)))
    }
}

fn int(n: u32) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(i64::from(n)))
}
