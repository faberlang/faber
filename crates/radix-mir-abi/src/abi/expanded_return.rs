//! Proof helper admitting static `f32` returned-tensor kernels with verified `TensorExpand` reads.

use std::collections::BTreeSet;

use crate::collection_recipe_ops::is_elementwise_collection_op;
use crate::local_ty::operand_ty;
use crate::tensor_expansion::{TensorExpansion, fold_expansion_witnesses};
use crate::tensor_type::{is_default_float_type, is_kernel_element_layout, tensor_literal_dims};
use crate::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirLayoutKind, MirLocalId, MirOperand,
    MirParamMode, MirPlaceBase, MirScalarLayout, MirStatement, MirStatementKind, MirTempId,
    MirTerminatorKind, MirType, MirValidationContext, MirValueId, MirValueKind,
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

fn is_f32_tensor_with_shape(
    ty: MirType,
    expected_shape: &[u64],
    validation: &MirValidationContext<'_>,
) -> bool {
    let Some(elem) = tensor_element_type(ty, validation) else {
        return false;
    };
    if !is_f32_scalar_type(elem, validation) {
        return false;
    }
    tensor_literal_dims(ty, validation).ok().as_deref() == Some(expected_shape)
}

fn is_f32_tensor_or_scalar(
    ty: MirType,
    expected_shape: &[u64],
    validation: &MirValidationContext<'_>,
) -> bool {
    is_f32_scalar_type(ty, validation) || is_f32_tensor_with_shape(ty, expected_shape, validation)
}

struct LiveTracker<'a> {
    slots: &'a mut BTreeSet<Slot>,
    values: &'a mut BTreeSet<MirValueId>,
    expanded_reads: &'a mut BTreeSet<MirLocalId>,
}

fn check_non_expanded_operand(
    function: &MirFunction,
    operand: &MirOperand,
    return_shape: &[u64],
    unequal_params: &BTreeSet<MirLocalId>,
    validation: &MirValidationContext<'_>,
    tracker: Option<&mut LiveTracker<'_>>,
) -> bool {
    match operand {
        MirOperand::Place(place) => {
            if !place.projections.is_empty() {
                return false;
            }
            if matches!(place.base, MirPlaceBase::Local(local) if unequal_params.contains(&local)) {
                return false;
            }
            let Some(ty) = operand_ty(function, operand) else {
                return false;
            };
            if !is_f32_tensor_or_scalar(ty, return_shape, validation) {
                return false;
            }
            if let Some(tracker) = tracker {
                tracker.slots.insert(Slot::from_base(&place.base));
            }
            true
        }
        MirOperand::Temp(temp) => {
            let Some(ty) = operand_ty(function, operand) else {
                return false;
            };
            if !is_f32_tensor_or_scalar(ty, return_shape, validation) {
                return false;
            }
            if let Some(tracker) = tracker {
                tracker.slots.insert(Slot::Temp(*temp));
            }
            true
        }
        MirOperand::Value(value) => {
            let Some(ty) = operand_ty(function, operand) else {
                return false;
            };
            if !is_f32_tensor_or_scalar(ty, return_shape, validation) {
                return false;
            }
            if let Some(tracker) = tracker {
                tracker.values.insert(*value);
            }
            true
        }
        MirOperand::Constant(constant) => matches!(constant, MirConstant::Float(_)),
    }
}

fn validate_tensor_expand_call(
    folded: &MirFunction,
    call: &crate::MirRuntimeCall,
    return_shape: &[u64],
    validation: &MirValidationContext<'_>,
) -> Option<MirLocalId> {
    let expansion = TensorExpansion::for_call(folded, call, validation)?;
    if expansion.result_shape != return_shape {
        return None;
    }
    if !is_f32_tensor_with_shape(call.return_ty, return_shape, validation) {
        return None;
    }
    let MirOperand::Place(source_place) = call.args.first()? else {
        return None;
    };
    if !source_place.projections.is_empty() {
        return None;
    }
    let MirPlaceBase::Local(source_local) = source_place.base else {
        return None;
    };
    let param = folded
        .params
        .iter()
        .find(|param| param.local == source_local)?;
    if !matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref) {
        return None;
    }
    if !is_f32_tensor_with_shape(param.ty, &expansion.source_shape, validation) {
        return None;
    }
    Some(source_local)
}

fn validate_statement(
    folded: &MirFunction,
    statement: &MirStatement,
    return_shape: &[u64],
    param_locals: &BTreeSet<MirLocalId>,
    unequal_params: &BTreeSet<MirLocalId>,
    validation: &MirValidationContext<'_>,
    mut tracker: Option<&mut LiveTracker<'_>>,
) -> bool {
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
    let dest_operand = match &destination.base {
        MirPlaceBase::Local(local) => MirOperand::Place(crate::MirPlace::local(*local)),
        MirPlaceBase::Temp(temp) => MirOperand::Temp(*temp),
    };
    let Some(dest_ty) = operand_ty(folded, &dest_operand) else {
        return false;
    };
    if !is_f32_tensor_or_scalar(dest_ty, return_shape, validation) {
        return false;
    }

    match &statement.kind {
        MirStatementKind::Assign { value, .. } => {
            if !is_f32_tensor_or_scalar(value.ty, return_shape, validation) {
                return false;
            }
            match &value.kind {
                MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                    check_non_expanded_operand(
                        folded,
                        operand,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker,
                    )
                }
                MirValueKind::Binary { lhs, rhs, .. } => {
                    check_non_expanded_operand(
                        folded,
                        lhs,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker.as_deref_mut(),
                    ) && check_non_expanded_operand(
                        folded,
                        rhs,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker,
                    )
                }
                MirValueKind::Closure(_)
                | MirValueKind::Option(_)
                | MirValueKind::TensorExtent { .. } => false,
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
            MirIntrinsic::Collection(MirCollectionOp::TensorExpand) => {
                let Some(source_local) =
                    validate_tensor_expand_call(folded, call, return_shape, validation)
                else {
                    return false;
                };
                if let Some(tracker) = tracker {
                    // Only `call.args[0]` supplies element values; `call.args[1]` is a shape
                    // witness only and never enters the value read set.
                    tracker.slots.insert(Slot::Local(source_local));
                    if unequal_params.contains(&source_local) {
                        tracker.expanded_reads.insert(source_local);
                    }
                }
                true
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorFill) => {
                if !is_f32_tensor_with_shape(call.return_ty, return_shape, validation) {
                    return false;
                }
                let Some((receiver, [scalar])) = call.args.split_first() else {
                    return false;
                };
                let scalar_ok = match scalar {
                    MirOperand::Constant(constant) => matches!(constant, MirConstant::Float(_)),
                    _ => operand_ty(folded, scalar)
                        .is_some_and(|ty| is_f32_scalar_type(ty, validation)),
                };
                check_non_expanded_operand(
                    folded,
                    receiver,
                    return_shape,
                    unequal_params,
                    validation,
                    tracker.as_deref_mut(),
                ) && scalar_ok
                    && check_non_expanded_operand(
                        folded,
                        scalar,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker,
                    )
            }
            MirIntrinsic::Collection(op)
                if is_elementwise_collection_op(*op)
                    && !matches!(
                        op,
                        MirCollectionOp::TensorExpand | MirCollectionOp::TensorShift
                    ) =>
            {
                if !is_f32_tensor_with_shape(call.return_ty, return_shape, validation) {
                    return false;
                }
                call.args.iter().all(|arg| {
                    check_non_expanded_operand(
                        folded,
                        arg,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker.as_deref_mut(),
                    )
                })
            }
            MirIntrinsic::TensorLift(_) => {
                if !is_f32_tensor_with_shape(call.return_ty, return_shape, validation) {
                    return false;
                }
                call.args.iter().all(|arg| {
                    check_non_expanded_operand(
                        folded,
                        arg,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker.as_deref_mut(),
                    )
                })
            }
            MirIntrinsic::Convert(conversion) => {
                if !is_f32_tensor_or_scalar(call.return_ty, return_shape, validation)
                    || !is_f32_tensor_or_scalar(conversion.source_ty, return_shape, validation)
                    || !is_f32_tensor_or_scalar(conversion.target_ty, return_shape, validation)
                {
                    return false;
                }
                call.args.iter().all(|arg| {
                    check_non_expanded_operand(
                        folded,
                        arg,
                        return_shape,
                        unequal_params,
                        validation,
                        tracker.as_deref_mut(),
                    )
                })
            }
            _ => false,
        },
        MirStatementKind::Construct { .. } | MirStatementKind::Call { .. } => false,
    }
}

/// Prove that a single-block returned-tensor kernel safely expands every unequal-count input
/// solely through verified static `f32` `TensorExpand` calls in a pure elementwise body.
///
/// Fails closed (`false`) on multi-block functions, non-`f32` or non-static tensor types,
/// `MutRef` parameters, witness-fold errors, incompatible expansion shapes, direct/unexpanded
/// reads of an unequal-count input, unused unequal-count inputs, or non-elementwise/impure ops
/// anywhere in the block (including dead statements).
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

    let Ok(return_shape) = tensor_literal_dims(function.return_ty, validation) else {
        return false;
    };
    if return_shape.is_empty() || return_shape.contains(&0) {
        return false;
    }
    if !is_f32_tensor_with_shape(function.return_ty, &return_shape, validation) {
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
    let mut unequal_params = BTreeSet::new();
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
                    let Ok(shape) = tensor_literal_dims(param.ty, validation) else {
                        return false;
                    };
                    if shape.is_empty()
                        || shape.contains(&0)
                        || shape
                            .iter()
                            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
                            != Some(count)
                        || !is_f32_tensor_with_shape(param.ty, &shape, validation)
                    {
                        return false;
                    }
                    unequal_params.insert(param.local);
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
    let mut expanded_reads = BTreeSet::new();
    {
        let mut tracker = LiveTracker {
            slots: &mut live_slots,
            values: &mut live_values,
            expanded_reads: &mut expanded_reads,
        };
        if !check_non_expanded_operand(
            &folded,
            return_operand,
            &return_shape,
            &unequal_params,
            validation,
            Some(&mut tracker),
        ) {
            return false;
        }
    }
    if operand_ty(&folded, return_operand)
        .is_none_or(|ty| !is_f32_tensor_with_shape(ty, &return_shape, validation))
    {
        return false;
    }

    for statement in block.statements.iter().rev() {
        let (destination, own_value) = match &statement.kind {
            MirStatementKind::Assign { place, value } => (Some(place), Some(value.id)),
            MirStatementKind::RuntimeCall { destination, .. } => (destination.as_ref(), None),
            MirStatementKind::Construct { destination, .. } => (Some(destination), None),
            MirStatementKind::Call { .. } => return false,
        };
        let slot_live = destination.is_some_and(|place| {
            place.projections.is_empty() && live_slots.remove(&Slot::from_base(&place.base))
        });
        let value_live = own_value.is_some_and(|id| live_values.remove(&id));
        let is_live = slot_live || value_live;
        let mut tracker = LiveTracker {
            slots: &mut live_slots,
            values: &mut live_values,
            expanded_reads: &mut expanded_reads,
        };
        if !validate_statement(
            &folded,
            statement,
            &return_shape,
            &param_locals,
            &unequal_params,
            validation,
            is_live.then_some(&mut tracker),
        ) {
            return false;
        }
    }

    unequal_params
        .iter()
        .all(|local| expanded_reads.contains(local))
}

#[cfg(test)]
#[path = "expanded_return_test.rs"]
mod tests;
