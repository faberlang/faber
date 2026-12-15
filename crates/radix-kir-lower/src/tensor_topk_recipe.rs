//! Bind isolated `MirCollectionOp::TensorTopk` kernel emissions to the KIR selection recipe.
//!
//! Validates either the top-k pair contract (values and `u32` indices) or the
//! index-only argsort output contract before constructing the KIR `Program`.

use std::collections::BTreeMap;

use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_mir::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirOperand, MirProjection, MirStatementKind,
    MirTerminatorKind, MirValueKind, abi::recipe_shape::TopkCall,
};

use crate::kernel_plan::{PlanDim, TopkPlan, multi_output_contract_valid};
use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
use crate::recipes::buffer_name;
use crate::tensor_topk::{TopkParam, TopkSpec, build, build_indices_only};
use crate::{KernelEmission, LowerError, RefusalClass};

/// Recognize the direct indices projection of an isolated top-k call.
pub(crate) fn returns_indices(function: &MirFunction) -> bool {
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    let [statement, tail @ ..] = block.statements.as_slice() else {
        return false;
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &statement.kind
    else {
        return false;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTopk)
        || !dest.projections.is_empty()
    {
        return false;
    }
    let mut result = dest.clone();
    result
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(1),
        )));
    for statement in tail {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        if !place.projections.is_empty()
            || !matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source)) if *source == result)
        {
            return false;
        }
        result = place.clone();
    }
    matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(MirOperand::Place(place))) if *place == result)
}

/// Lower an isolated `TensorTopk` kernel emission to a KIR [`Program`].
///
/// Returns `Ok(None)` when `plan.is_zero_volume()` (such as `K = 0` or a zero
/// unselected dimension), avoiding any selection dispatch.
///
/// # Errors
///
/// Refuses fused bodies (`LowerError::NotYet`) and malformed/mismatched bindings,
/// output element types, or geometry (`LowerError::Shape`).
pub fn lower_kernel(
    name: &str,
    emission: &KernelEmission,
    plan: &TopkPlan,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Option<Program>, LowerError> {
    let fused = || LowerError::NotYet {
        recipe: "tensor topk inside a larger kernel body",
    };
    let mismatch = |reason: &'static str| LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    };

    if !plan.is_valid() {
        return Err(mismatch("tensor topk plan is invalid"));
    }
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let [head, tail @ ..] = block.statements.as_slice() else {
        return Err(fused());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &head.kind
    else {
        return Err(fused());
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTopk) {
        return Err(mismatch("kernel body call is not TensorTopk"));
    }
    let topk_call =
        TopkCall::of(&call.args).ok_or_else(|| mismatch("malformed TensorTopk call"))?;
    if topk_call.selection != plan.selection
        || topk_call.axis != plan.axis
        || topk_call.descending != plan.descending
    {
        return Err(mismatch("TensorTopk call operands disagree with plan"));
    }

    let indices_only = returns_indices(&emission.function);
    if indices_only != plan.indices_only {
        return Err(mismatch("TensorTopk result projection disagrees with plan"));
    }
    let returned = if indices_only {
        true
    } else {
        let mut result = slot_of_place(dest).ok_or_else(fused)?;
        for statement in tail {
            match &statement.kind {
                MirStatementKind::Assign { place, value } if matches!(&value.kind, MirValueKind::Operand(value) if slot_of_operand(value) == Some(result)) =>
                {
                    result = slot_of_place(place).ok_or_else(fused)?;
                }
                _ => return Err(fused()),
            }
        }
        match &block.terminator.kind {
            MirTerminatorKind::Return(Some(value)) => slot_of_operand(value) == Some(result),
            MirTerminatorKind::Return(None) => {
                emission.signature.output.source_local.map(Slot::Local) == Some(result)
            }
            _ => false,
        }
    };
    if !returned {
        return Err(mismatch("TensorTopk result is not returned by kernel"));
    }

    let sig = &emission.signature;
    if !multi_output_contract_valid(sig)
        || sig.extra_outputs.len() != usize::from(!indices_only)
        || !sig.extra_inputs.is_empty()
        || !sig.accumulation_buffers.is_empty()
    {
        return Err(mismatch(
            "tensor ordering requires one input and its declared write-only outputs",
        ));
    }
    let Some(Slot::Local(input_local)) = slot_of_operand(topk_call.input) else {
        return Err(mismatch("TensorTopk input operand is not a local"));
    };
    if sig.input.source_local != Some(input_local) {
        return Err(mismatch(
            "TensorTopk input resource disagrees with call operand",
        ));
    }

    let check_resource = |resource: &MirKernelResource, access| {
        resource.kind == MirKernelResourceKind::StorageBuffer
            && resource.group == 0
            && resource.access == access
    };
    let input_res = &sig.input;
    let values_res = (!indices_only).then_some(&sig.output);
    let indices_res = if indices_only {
        &sig.output
    } else {
        &sig.extra_outputs[0]
    };
    if !check_resource(input_res, MirKernelResourceAccess::Read)
        || values_res.is_some_and(|r| !check_resource(r, MirKernelResourceAccess::Write))
        || !check_resource(indices_res, MirKernelResourceAccess::Write)
    {
        return Err(mismatch("TensorTopk resource access or kind mismatch"));
    }
    if input_res.binding == indices_res.binding
        || values_res
            .is_some_and(|r| input_res.binding == r.binding || r.binding == indices_res.binding)
    {
        return Err(mismatch("TensorTopk buffer bindings must be distinct"));
    }

    let Some(&input_elem) = elems.get(&input_res.binding) else {
        return Err(mismatch("TensorTopk input element type missing"));
    };
    if values_res.is_some_and(|r| elems.get(&r.binding) != Some(&input_elem)) {
        return Err(mismatch(
            "TensorTopk values output element type does not match input",
        ));
    }
    if elems.get(&indices_res.binding) != Some(&ScalarType::U32) {
        return Err(mismatch(
            "TensorTopk indices output element type must be u32",
        ));
    }

    if let Some((input_count, output_count)) = plan.literal_counts()
        && (input_res.element_count != input_count
            || values_res.is_some_and(|r| r.element_count != output_count)
            || indices_res.element_count != output_count)
    {
        return Err(mismatch(
            "TensorTopk resource element counts disagree with plan",
        ));
    }

    let input_name = buffer_name(input_res.binding);
    let indices_name = buffer_name(indices_res.binding);

    let axis = usize::try_from(plan.axis).map_err(|_| mismatch("TensorTopk axis overflow"))?;
    let mut extent_params = Vec::new();
    let mut product_size = |range: std::ops::Range<usize>| -> Result<Size, LowerError> {
        // A zero factor makes the slice domain empty, even when another factor
        // is symbolic. Keep it literal so the builder takes its no-kernel path.
        if range.clone().any(|i| plan.dims[i] == PlanDim::Literal(0)) {
            return Ok(Size::lit(0));
        }
        let mut acc = Size::lit(1);
        for dim_idx in range {
            let factor = match plan.dims[dim_idx] {
                PlanDim::Literal(v) => Size::lit(v),
                PlanDim::Runtime => {
                    let axis_u8 = u8::try_from(dim_idx)
                        .map_err(|_| mismatch("TensorTopk runtime axis exceeds u8"))?;
                    extent_params.push(TopkParam::Extent {
                        buffer: input_name.clone(),
                        axis: axis_u8,
                    });
                    Size::extent(&input_name, axis_u8)
                }
            };
            acc = if acc == Size::lit(1) {
                factor
            } else {
                Size::Mul(Box::new(acc), Box::new(factor))
            };
        }
        Ok(acc)
    };
    let outer = product_size(0..axis)?;
    let inner = product_size((axis + 1)..plan.dims.len())?;
    use radix_mir::abi::recipe_shape::TopkSelection;
    let (width, k, runtime_width) = match (plan.dims[axis], plan.selection) {
        (PlanDim::Literal(width), TopkSelection::FullAxis) => (width, width, None),
        (PlanDim::Literal(width), TopkSelection::Fixed(k)) => (width, k, None),
        (PlanDim::Runtime, TopkSelection::FullAxis) => {
            let axis_u8 =
                u8::try_from(axis).map_err(|_| mismatch("TensorTopk runtime axis exceeds u8"))?;
            extent_params.push(TopkParam::Extent {
                buffer: input_name.clone(),
                axis: axis_u8,
            });
            (0, 0, Some(Size::extent(&input_name, axis_u8)))
        }
        (PlanDim::Runtime, TopkSelection::Fixed(0)) => (0, 0, None),
        _ => {
            return Err(mismatch(
                "TensorTopk with positive k requires a static selected axis extent",
            ));
        }
    };

    let mut ordered_buffers: BTreeMap<u32, TopkParam> = BTreeMap::new();
    ordered_buffers.insert(input_res.binding, TopkParam::Input(input_name, input_elem));
    if let Some(values_res) = values_res {
        ordered_buffers.insert(
            values_res.binding,
            TopkParam::ValuesOut(buffer_name(values_res.binding), input_elem),
        );
    }
    ordered_buffers.insert(indices_res.binding, TopkParam::IndicesOut(indices_name));
    let mut params: Vec<TopkParam> = ordered_buffers.into_values().collect();
    params.extend(extent_params);

    let spec = TopkSpec {
        name: name.to_owned(),
        outer,
        width,
        inner,
        k,
        runtime_width,
        descending: plan.descending,
        elem: input_elem,
        params,
        determinism,
    };
    if indices_only {
        build_indices_only(&spec, target, tier)
    } else {
        build(&spec, target, tier)
    }
}
