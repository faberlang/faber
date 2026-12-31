//! Recognize a single-use static permutation chain consumed as a product's right operand.

use crate::kernel_plan::MatMulRightView;
use crate::product::RightLayout;
use crate::product_recipe::{Slot, slot_of_operand};
use radix_mir::read_analysis::statement_destination_place;
use radix_mir::tensor_type::tensor_literal_dims;
use radix_mir::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase,
    MirStatementKind, MirStridedView, MirValidationContext, MirValueKind,
};
use std::ops::Range;

/// Indices in the function's single block, excluding the product itself.
#[doc(hidden)]
pub struct ProductViewChain<'a> {
    pub statements: Range<usize>,
    pub source: &'a MirPlace,
}

/// Only remove storage for a forward/permute chain whose slots and assignment values are not
/// independently observed. The chain ends at the right operand, not at an extent match.
#[doc(hidden)]
pub fn product_view_chain(
    function: &MirFunction,
    product_index: usize,
) -> Option<ProductViewChain<'_>> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &block.statements.get(product_index)?.kind
    else {
        return None;
    };
    let [_, right] = call.args.as_slice() else {
        return None;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
        || !destination.projections.is_empty()
        || !matches!(
            block.terminator.kind,
            radix_mir::MirTerminatorKind::Return(_)
        )
    {
        return None;
    }
    let mut operand = right;
    let mut start = product_index;
    let mut permuted = false;
    while let Some(statement) = start.checked_sub(1).and_then(|i| block.statements.get(i)) {
        let Some(slot) = slot_of_operand(operand) else {
            break;
        };
        let base = match slot {
            Slot::Local(local) => MirPlaceBase::Local(local),
            Slot::Temp(temp) => MirPlaceBase::Temp(temp),
        };
        let Some(destination) = statement_destination_place(statement) else {
            break;
        };
        if destination.base != base || !destination.projections.is_empty() {
            break;
        }
        let source = match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => {
                let (MirIntrinsic::TensorPermute(map), [source]) =
                    (&call.intrinsic, call.args.as_slice())
                else {
                    break;
                };
                // The rank-two swap continues to use the resident OutIn route.
                if !(3..=4).contains(&map.rank()) {
                    return None;
                }
                permuted = true;
                source
            }
            MirStatementKind::Assign { value, .. } => {
                let MirValueKind::Operand(source) = &value.kind else {
                    break;
                };
                if crate::kernel_plan::permute_forward_value_is_read(function, value.id) {
                    return None;
                }
                source
            }
            _ => break,
        };
        if matches!(base, MirPlaceBase::Local(local) if function.params.iter().any(|p| p.local == local))
            || crate::kernel_plan::permute_slot_read_count(function, &base) != 1
            || block
                .statements
                .iter()
                .filter(|s| statement_destination_place(s).is_some_and(|p| p.base == base))
                .count()
                != 1
        {
            return None;
        }
        operand = source;
        start -= 1;
    }
    let MirOperand::Place(source) = operand else {
        return None;
    };
    let MirPlaceBase::Local(local) = source.base else {
        return None;
    };
    if !permuted {
        return None;
    }
    let mut writers = block
        .statements
        .iter()
        .enumerate()
        .filter(|(_, s)| statement_destination_place(s).is_some_and(|p| p.base == source.base));
    match writers.next() {
        None if function.params.iter().any(|p| p.local == local) => {}
        Some((i, statement))
            if i < start
                && !function.params.iter().any(|p| p.local == local)
                && writers.next().is_none()
                && statement_destination_place(statement)
                    .is_some_and(|p| p.projections.is_empty())
                && matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::Collection(op)
                    if crate::device_program_plans::is_elementwise_collection_op(op)
                        || crate::device_program_plans::is_recipe_op(op)
                            && op != MirCollectionOp::TensorSumAxis)) => {}
        _ => return None,
    }
    // A projection may seed the chain, never index an already strided intermediate.
    if !source.projections.is_empty()
        && !matches!(
            block.statements[start].kind,
            MirStatementKind::RuntimeCall { .. }
        )
    {
        return None;
    }
    Some(ProductViewChain {
        statements: start..product_index,
        source,
    })
}

/// Resolve the physical layout using the maps carried by MIR, never by matching extents.
pub(crate) fn resolve_product_view(
    function: &MirFunction,
    product_index: usize,
    chain: &ProductViewChain<'_>,
    validation: &MirValidationContext<'_>,
) -> Option<MatMulRightView> {
    let MirPlaceBase::Local(source) = chain.source.base else {
        return None;
    };
    let source_ty = radix_mir::local_ty::local_ty(function, source)?;
    let backing_dims = tensor_literal_dims(source_ty, validation).ok()?;
    let element = radix_mir::abi::tensor_element_type(source_ty, validation)?;
    let dense = MirStridedView::contiguous(backing_dims.clone(), 0)?;
    let mut view = match chain.source.projections.as_slice() {
        [] => dense,
        [projection] => {
            let i = match projection.index_operand()? {
                MirOperand::Constant(MirConstant::Int(i)) => u64::try_from(*i).ok()?,
                MirOperand::Constant(MirConstant::UInt(i)) => *i,
                _ => return None,
            };
            let [leading, dims @ ..] = backing_dims.as_slice() else {
                return None;
            };
            if i >= *leading {
                return None;
            }
            let (stride, strides) = dense.strides().split_first()?;
            MirStridedView::new(dims.to_vec(), strides.to_vec(), i.checked_mul(*stride)?)?
        }
        _ => return None,
    };
    let statements = &function.blocks[0].statements;
    for statement in &statements[chain.statements.clone()] {
        let ty = match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => {
                let MirIntrinsic::TensorPermute(map) = &call.intrinsic else {
                    return None;
                };
                view = view.permute(map)?;
                call.return_ty
            }
            MirStatementKind::Assign { value, .. } => value.ty,
            _ => return None,
        };
        let destination = statement_destination_place(statement)?;
        let dest_ty =
            radix_mir::local_ty::operand_ty(function, &MirOperand::Place(destination.clone()))?;
        for ty in [ty, dest_ty] {
            if tensor_literal_dims(ty, validation).ok()? != view.dims()
                || radix_mir::abi::tensor_element_type(ty, validation)? != element
            {
                return None;
            }
        }
    }
    let MirStatementKind::RuntimeCall { call, .. } = &statements[product_index].kind else {
        return None;
    };
    let left = call.args.first()?;
    if !matches!(slot_of_operand(left), Some(Slot::Local(_))) {
        return None;
    }
    let left_ty = radix_mir::local_ty::operand_ty(function, left)?;
    let left_dims = tensor_literal_dims(left_ty, validation).ok()?;
    if left_dims.contains(&0) || view.dims().contains(&0) {
        return None;
    }
    let (&n, _) = view.dims().split_last()?;
    let (_, output_prefix) = left_dims.split_last()?;
    output_prefix
        .iter()
        .try_fold(n, |count, &dim| count.checked_mul(dim))?;
    for ty in [left_ty, source_ty, call.return_ty] {
        let layout = validation.layouts.layout_for_type(ty).ok()?;
        if !matches!(layout.kind, radix_mir::MirLayoutKind::DeviceView(view)
            if matches!(view.element.scalar(), Some(radix_mir::MirScalarLayout::F32 | radix_mir::MirScalarLayout::Bf16)))
        {
            return None;
        }
    }
    let right = MatMulRightView {
        source,
        backing_dims,
        view,
    };
    right.backing_count()?;
    right.layout()?;
    Some(right)
}

/// Reuse the original function's observation proof when planning a cloned slice.
pub(crate) fn product_view_in_slice(
    slice: &MirFunction,
    original: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<(Range<usize>, MatMulRightView)> {
    let [block] = slice.blocks.as_slice() else {
        return None;
    };
    let [original_block] = original.blocks.as_slice() else {
        return None;
    };
    block.statements.iter().enumerate().find_map(|(index, _)| {
        let chain = product_view_chain(slice, index)?;
        let body = &block.statements[chain.statements.start..=index];
        // Window equality also proves that decomposition has not removed a statement
        // between the view and the product or moved the product to a different slice.
        let start = original_block
            .statements
            .windows(body.len())
            .position(|window| window == body)?;
        let end = start + body.len() - 1;
        let source_chain = product_view_chain(original, end)?;
        if source_chain.statements.start != start {
            return None;
        }
        let view = resolve_product_view(slice, index, &chain, validation)?;
        Some((chain.statements, view))
    })
}

impl MatMulRightView {
    /// Collapse the leading axes only when a single constant stride represents their
    /// row-major batch walk. A ranked permutation need not preserve this property.
    #[doc(hidden)]
    pub fn layout(&self) -> Option<RightLayout> {
        let (batch, _) = self
            .view
            .dims()
            .split_at(self.view.dims().len().checked_sub(2)?);
        let (leading, strides) = self.view.strides().split_at(batch.len());
        let stride_batch = batch
            .iter()
            .zip(leading)
            .rev()
            .find_map(|(&dim, &stride)| (dim > 1).then_some(stride))
            .unwrap_or_else(|| leading.last().copied().unwrap_or(0));
        let mut expected = stride_batch;
        for (&dim, &stride) in batch.iter().zip(leading).rev() {
            if dim > 1 && stride != expected {
                return None;
            }
            expected = expected.checked_mul(dim)?;
        }
        let &[stride_k, stride_n] = strides else {
            return None;
        };
        Some(RightLayout::Strided {
            stride_batch,
            stride_k,
            stride_n,
            offset: self.view.offset(),
        })
    }

    #[doc(hidden)]
    pub fn backing_count(&self) -> Option<u64> {
        self.backing_dims
            .iter()
            .try_fold(1u64, |n, &dim| n.checked_mul(dim))
    }
}
