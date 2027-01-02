//! Proof helper admitting static `f32` returned-tensor kernels with verified `TensorExpand` reads.

use std::collections::{BTreeMap, BTreeSet};

use crate::collection_recipe_ops::is_elementwise_collection_op;
use crate::tensor_expansion::{TensorExpansion, fold_expansion_witnesses};
use crate::tensor_type::{is_default_float_type, is_kernel_element_layout, tensor_literal_dims};
use crate::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirLayoutKind, MirLocalId, MirOperand,
    MirParamMode, MirPlaceBase, MirScalarLayout, MirStatementKind, MirTempId, MirTerminatorKind,
    MirType, MirValidationContext, MirValueId, MirValueKind,
};

use super::{device_view_element_count, tensor_element_type, vector_param_layout};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl Slot {
    fn from_base(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(*local),
            MirPlaceBase::Temp(temp) => Self::Temp(*temp),
        }
    }
}

fn is_f32_scalar_type(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    !is_default_float_type(ty, validation)
        && matches!(
            validation
                .layouts
                .layout_for_type(ty)
                .map(|layout| layout.kind),
            Ok(MirLayoutKind::Scalar(MirScalarLayout::F32))
        )
}

fn record_live_operand(
    operand: &MirOperand,
    unequal_params: &BTreeMap<MirLocalId, Vec<u64>>,
    live_slots: &mut BTreeSet<Slot>,
    live_values: &mut BTreeSet<MirValueId>,
) -> bool {
    match operand {
        MirOperand::Place(place) => {
            if !place.projections.is_empty() {
                return false;
            }
            if matches!(place.base, MirPlaceBase::Local(local) if unequal_params.contains_key(&local))
            {
                return false;
            }
            live_slots.insert(Slot::from_base(&place.base));
            true
        }
        MirOperand::Temp(temp) => {
            live_slots.insert(Slot::Temp(*temp));
            true
        }
        MirOperand::Value(value) => {
            live_values.insert(*value);
            true
        }
        MirOperand::Constant(_) => true,
    }
}

/// Prove that a single-block returned-tensor kernel safely expands every unequal-count input
/// solely through verified static `f32` `TensorExpand` calls in a pure elementwise body.
///
/// Fails closed (`false`) on multi-block functions, non-`f32` or non-static tensor types,
/// `MutRef` parameters, witness-fold errors, incompatible expansion shapes, direct/unexpanded
/// reads of an unequal-count input, unused unequal-count inputs, or non-elementwise/impure ops.
pub(super) fn is_proven_expanded_return_kernel(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> bool {
    if function.blocks.len() != 1
        || function.error_ty.is_some()
        || function.is_async
        || function.is_generator
    {
        return false;
    }
    if function
        .params
        .iter()
        .any(|param| !matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref))
    {
        return false;
    }

    let Some(return_elem) = tensor_element_type(function.return_ty, validation) else {
        return false;
    };
    if !is_f32_scalar_type(return_elem, validation) {
        return false;
    }
    let Ok(return_shape) = tensor_literal_dims(function.return_ty, validation) else {
        return false;
    };
    if return_shape.is_empty() || return_shape.contains(&0) {
        return false;
    }
    let Ok(return_element_count) = device_view_element_count(function.return_ty, validation) else {
        return false;
    };
    if return_shape
        .iter()
        .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
        != Some(return_element_count)
    {
        return false;
    }

    let Ok(folded) = fold_expansion_witnesses(function, validation) else {
        return false;
    };
    let [block] = folded.blocks.as_slice() else {
        return false;
    };
    let MirTerminatorKind::Return(Some(return_operand)) = &block.terminator.kind else {
        return false;
    };

    let mut param_locals = BTreeSet::new();
    let mut unequal_params = BTreeMap::new();
    for param in &folded.params {
        param_locals.insert(param.local);
        let Ok(layout) = validation.layouts.layout_for_type(param.ty) else {
            return false;
        };
        match layout.kind {
            MirLayoutKind::Scalar(scalar)
                if is_kernel_element_layout(scalar)
                    && !is_default_float_type(param.ty, validation) => {}
            MirLayoutKind::DeviceVector(_) => {
                if !matches!(vector_param_layout(param.ty, validation), Ok(Some(_))) {
                    return false;
                }
            }
            MirLayoutKind::DeviceView(_) => {
                let Ok(count) = device_view_element_count(param.ty, validation) else {
                    return false;
                };
                if count != return_element_count {
                    let Some(elem) = tensor_element_type(param.ty, validation) else {
                        return false;
                    };
                    if !is_f32_scalar_type(elem, validation) {
                        return false;
                    }
                    let Ok(shape) = tensor_literal_dims(param.ty, validation) else {
                        return false;
                    };
                    if shape.is_empty() || shape.contains(&0) {
                        return false;
                    }
                    unequal_params.insert(param.local, shape);
                }
            }
            _ => return false,
        }
    }
    if unequal_params.is_empty() {
        return false;
    }

    let mut live_slots = BTreeSet::new();
    let mut live_values = BTreeSet::new();
    if !record_live_operand(
        return_operand,
        &unequal_params,
        &mut live_slots,
        &mut live_values,
    ) {
        return false;
    }

    // Refuse any side-effecting call, destination-free statement, projected write, or
    // parameter write anywhere in the block before tracing the live elementwise slice.
    for statement in &block.statements {
        if matches!(statement.kind, MirStatementKind::Call { .. }) {
            return false;
        }
        let Some(destination) = crate::read_analysis::statement_destination_place(statement) else {
            return false;
        };
        if !destination.projections.is_empty() {
            return false;
        }
        if matches!(destination.base, MirPlaceBase::Local(local) if param_locals.contains(&local)) {
            return false;
        }
    }

    let mut expanded_reads = BTreeSet::new();
    for statement in block.statements.iter().rev() {
        let (destination, own_value) = match &statement.kind {
            MirStatementKind::Assign { place, value } => (Some(place), Some(value.id)),
            MirStatementKind::RuntimeCall { destination, .. } => (destination.as_ref(), None),
            MirStatementKind::Construct { destination, .. } => (Some(destination), None),
            MirStatementKind::Call { .. } => return false,
        };
        let is_live = destination
            .is_some_and(|place| live_slots.contains(&Slot::from_base(&place.base)))
            || own_value.is_some_and(|id| live_values.contains(&id));
        if !is_live {
            continue;
        }

        match &statement.kind {
            MirStatementKind::Assign { value, .. } => match &value.kind {
                MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                    if !record_live_operand(
                        operand,
                        &unequal_params,
                        &mut live_slots,
                        &mut live_values,
                    ) {
                        return false;
                    }
                }
                MirValueKind::Binary { lhs, rhs, .. } => {
                    if !record_live_operand(lhs, &unequal_params, &mut live_slots, &mut live_values)
                        || !record_live_operand(
                            rhs,
                            &unequal_params,
                            &mut live_slots,
                            &mut live_values,
                        )
                    {
                        return false;
                    }
                }
                MirValueKind::Closure(_)
                | MirValueKind::Option(_)
                | MirValueKind::TensorExtent { .. } => return false,
            },
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::Collection(MirCollectionOp::TensorExpand) => {
                    let Some(expansion) = TensorExpansion::for_call(&folded, call, validation)
                    else {
                        return false;
                    };
                    if expansion.result_shape != return_shape {
                        return false;
                    }
                    let Some(result_elem) = tensor_element_type(call.return_ty, validation) else {
                        return false;
                    };
                    if !is_f32_scalar_type(result_elem, validation) {
                        return false;
                    }
                    if tensor_literal_dims(call.return_ty, validation)
                        .ok()
                        .as_deref()
                        != Some(return_shape.as_slice())
                    {
                        return false;
                    }
                    let Some(MirOperand::Place(source_place)) = call.args.first() else {
                        return false;
                    };
                    if !source_place.projections.is_empty() {
                        return false;
                    }
                    let MirPlaceBase::Local(source_local) = source_place.base else {
                        return false;
                    };
                    let Some(param) = folded
                        .params
                        .iter()
                        .find(|param| param.local == source_local)
                    else {
                        return false;
                    };
                    if !matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref) {
                        return false;
                    }
                    let Some(param_elem) = tensor_element_type(param.ty, validation) else {
                        return false;
                    };
                    if !is_f32_scalar_type(param_elem, validation) {
                        return false;
                    }
                    if tensor_literal_dims(param.ty, validation).ok().as_deref()
                        != Some(expansion.source_shape.as_slice())
                    {
                        return false;
                    }
                    // Only `call.args[0]` supplies element values; `call.args[1]` is a shape
                    // witness only and never enters the value read set.
                    live_slots.insert(Slot::Local(source_local));
                    if unequal_params.contains_key(&source_local) {
                        expanded_reads.insert(source_local);
                    }
                }
                MirIntrinsic::Collection(MirCollectionOp::TensorFill) => {
                    let Some((receiver, rest)) = call.args.split_first() else {
                        return false;
                    };
                    if matches!(receiver, MirOperand::Place(place) if matches!(place.base, MirPlaceBase::Local(local) if unequal_params.contains_key(&local)))
                    {
                        return false;
                    }
                    for arg in rest {
                        if !record_live_operand(
                            arg,
                            &unequal_params,
                            &mut live_slots,
                            &mut live_values,
                        ) {
                            return false;
                        }
                    }
                }
                MirIntrinsic::Collection(op)
                    if is_elementwise_collection_op(*op)
                        && !matches!(
                            op,
                            MirCollectionOp::TensorExpand | MirCollectionOp::TensorShift
                        ) =>
                {
                    for arg in &call.args {
                        if !record_live_operand(
                            arg,
                            &unequal_params,
                            &mut live_slots,
                            &mut live_values,
                        ) {
                            return false;
                        }
                    }
                }
                MirIntrinsic::TensorLift(_) | MirIntrinsic::Convert(_) => {
                    for arg in &call.args {
                        if !record_live_operand(
                            arg,
                            &unequal_params,
                            &mut live_slots,
                            &mut live_values,
                        ) {
                            return false;
                        }
                    }
                }
                _ => return false,
            },
            MirStatementKind::Construct { .. } | MirStatementKind::Call { .. } => return false,
        }
    }

    unequal_params
        .keys()
        .all(|local| expanded_reads.contains(local))
}

#[cfg(test)]
#[path = "expanded_return_test.rs"]
mod tests;
