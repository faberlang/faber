//! Bind the isolated integer loss or its logits VJP to the fused KIR ABI.

use std::collections::BTreeMap;

use radix_kir::{Determinism, KernelTier, Program, ScalarType, StageWork, Target};
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirKernelResourceAccess, MirKernelResourceKind,
    MirStatementKind, MirTerminatorKind, MirValueKind,
};

use crate::crux_entropia_int::{IntegerCrossEntropyParam, build_bound, build_vjp_bound};
use crate::kernel_plan::IntegerCrossEntropyPlan;
use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
use crate::recipes::buffer_name;
use crate::{KernelEmission, LowerError, RefusalClass};

/// Build the selected fused operation, with parameters in physical binding order.
///
/// # Errors
/// Refuses non-isolated calls, incompatible signatures or element types, and
/// unsupported KIR dimensions. A refusal never selects a dense recipe.
pub fn lower_kernel(
    name: &str,
    emission: &KernelEmission,
    plan: &IntegerCrossEntropyPlan,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    let fused = || LowerError::NotYet {
        recipe: "integer cross-entropy inside a larger kernel body",
    };
    let mismatch = || LowerError::Shape {
        reason: "integer cross-entropy buffers differ from the typed call",
        class: RefusalClass::Impossible,
    };
    let storage = || LowerError::Shape {
        reason: "fused integer cross-entropy requires f32 logits, weights, upstream and output, and matching i32/u32 IDs",
        class: RefusalClass::Impossible,
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let [statement, tail @ ..] = block.statements.as_slice() else {
        return Err(fused());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &statement.kind
    else {
        return Err(fused());
    };
    let op = if plan.vjp {
        MirCollectionOp::TensorCruxEntropiaIntegerVjp
    } else {
        MirCollectionOp::TensorCruxEntropiaInteger
    };
    if call.intrinsic != MirIntrinsic::Collection(op)
        || call.args.len() != 2 + usize::from(plan.weighted) + usize::from(plan.vjp)
    {
        return Err(mismatch());
    }
    let mut result = slot_of_place(destination).ok_or_else(fused)?;
    for statement in tail {
        match &statement.kind {
            MirStatementKind::Assign { place, value } if matches!(&value.kind, MirValueKind::Operand(arg) if slot_of_operand(arg) == Some(result)) =>
            {
                result = slot_of_place(place).ok_or_else(fused)?;
            }
            _ => return Err(fused()),
        }
    }
    let sig = &emission.signature;
    if !match &block.terminator.kind {
        MirTerminatorKind::Return(Some(arg)) => slot_of_operand(arg) == Some(result),
        MirTerminatorKind::Return(None) => sig
            .output
            .source_local
            .is_some_and(|local| result == Slot::Local(local)),
        _ => false,
    } {
        return Err(fused());
    }
    if !sig.extra_outputs.is_empty() || !sig.accumulation_buffers.is_empty() {
        return Err(mismatch());
    }
    let inputs = std::iter::once(&sig.input)
        .chain(&sig.extra_inputs)
        .collect::<Vec<_>>();
    let rows = u64::from(plan.rows);
    let count = rows * u64::from(plan.width);
    let mut params = BTreeMap::new();
    for (i, arg) in call.args.iter().enumerate() {
        let Some(Slot::Local(local)) = slot_of_operand(arg) else {
            return Err(mismatch());
        };
        let [resource] = inputs
            .iter()
            .copied()
            .filter(|r| r.source_local == Some(local))
            .collect::<Vec<_>>()[..]
        else {
            return Err(mismatch());
        };
        let name = buffer_name(resource.binding);
        let (param, elem, count) = match i {
            0 => (
                IntegerCrossEntropyParam::Logits(name),
                ScalarType::F32,
                count,
            ),
            1 => (IntegerCrossEntropyParam::Ids(name), plan.ids, rows),
            2 if plan.weighted => (
                IntegerCrossEntropyParam::Weights(name),
                ScalarType::F32,
                rows,
            ),
            _ => (IntegerCrossEntropyParam::Upstream(name), ScalarType::F32, 1),
        };
        if elems.get(&resource.binding) != Some(&elem) {
            return Err(storage());
        }
        if resource.kind != MirKernelResourceKind::StorageBuffer
            || resource.group != 0
            || resource.access != MirKernelResourceAccess::Read
            || resource.element_count != count
            || params.insert(resource.binding, param).is_some()
        {
            return Err(mismatch());
        }
    }
    let output = &sig.output;
    if elems.get(&output.binding) != Some(&ScalarType::F32) {
        return Err(storage());
    }
    if params.len() != inputs.len()
        || output.kind != MirKernelResourceKind::StorageBuffer
        || output.group != 0
        || output.access != MirKernelResourceAccess::Write
        || output.element_count != if plan.vjp { count } else { 1 }
        || params
            .insert(
                output.binding,
                IntegerCrossEntropyParam::Output(buffer_name(output.binding)),
            )
            .is_some()
    {
        return Err(mismatch());
    }
    let params = params.into_values().collect::<Vec<_>>();
    let build = if plan.vjp {
        build_vjp_bound
    } else {
        build_bound
    };
    let mut program = build(plan.rows, plan.width, plan.ids, &params, target)?;
    program.name = name.to_owned();
    program.tier = tier;
    program.determinism = determinism;
    for stage in &mut program.stages {
        if let StageWork::Kernel(kernel) = &mut stage.work {
            kernel.name = name.to_owned();
        }
    }
    Ok(program)
}
