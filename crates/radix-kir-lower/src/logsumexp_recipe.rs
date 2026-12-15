//! Bind isolated log-sum-exp calls to the strided recipes by MIR operand identity.

use std::collections::BTreeMap;

use radix_kir::{Determinism, KernelTier, Program, ScalarType, StageWork, Target};
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirIntrinsic,
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirStatementKind,
    MirTerminatorKind, MirValueKind, abi::recipe_shape::LogSumExpCall,
};

use crate::kernel_plan::LogSumExpPlan;
use crate::logsumexp::{Role, build_strided_bound, build_vjp_strided_bound};
use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
use crate::recipes::buffer_name;
use crate::{KernelEmission, LowerError, RefusalClass};

/// Lower an isolated primal or VJP using the actual input and output buffers.
///
/// # Errors
/// Refuses unsupported bodies, incompatible bindings or geometry, and target limits.
pub fn lower_kernel(
    name: &str,
    emission: &KernelEmission,
    plan: &LogSumExpPlan,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    let fused = || LowerError::NotYet {
        recipe: "logsumexp inside a larger kernel body",
    };
    let mismatch = || LowerError::Shape {
        reason: "logsumexp buffers differ from the typed call",
        class: RefusalClass::Impossible,
    };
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
    let op = if plan.vjp {
        MirCollectionOp::TensorLogSumExpVjp
    } else {
        MirCollectionOp::TensorLogSumExp
    };
    if call.intrinsic != MirIntrinsic::Collection(op) {
        return Err(mismatch());
    }
    let call = LogSumExpCall::of(op, &call.args).ok_or_else(mismatch)?;
    if call.axis != plan.axis {
        return Err(mismatch());
    }
    let sig = &emission.signature;
    let mut result = slot_of_place(dest).ok_or_else(fused)?;
    let mut wrapped = None;
    for statement in tail {
        match &statement.kind {
            MirStatementKind::Assign { place, value }
                if wrapped.is_none()
                    && matches!(&value.kind, MirValueKind::Operand(value) if slot_of_operand(value) == Some(result)) =>
            {
                result = slot_of_place(place).ok_or_else(fused)?;
            }
            // The backward companion returns a singleton gradient tuple. Its
            // host-side result assembly does not change the written tensor slot.
            MirStatementKind::Construct {
                destination,
                aggregate,
            } if plan.vjp && matches!(aggregate.kind, MirAggregateKind::Tuple) => {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(fused());
                };
                let [MirAggregateItem::Operand(value)] = items.as_slice() else {
                    return Err(fused());
                };
                if slot_of_operand(value) != Some(result) {
                    return Err(fused());
                }
                wrapped = Some(slot_of_place(destination).ok_or_else(fused)?);
            }
            _ => return Err(fused()),
        }
    }
    let returned = match &block.terminator.kind {
        MirTerminatorKind::Return(Some(value)) => {
            slot_of_operand(value) == Some(wrapped.unwrap_or(result))
        }
        MirTerminatorKind::Return(None) => sig.output.source_local.map(Slot::Local) == Some(result),
        _ => false,
    };
    if !returned
        || sig
            .output
            .source_local
            .is_some_and(|local| Slot::Local(local) != result)
        || !sig.extra_outputs.is_empty()
        || !sig.accumulation_buffers.is_empty()
        || sig.extra_inputs.len() != usize::from(plan.vjp)
    {
        return Err(mismatch());
    }
    let (rows, full) = plan.counts().ok_or_else(mismatch)?;
    let rows = u64::from(rows);
    let check = |resource: &MirKernelResource, access, count| {
        resource.kind == MirKernelResourceKind::StorageBuffer
            && resource.group == 0
            && resource.access == access
            && resource.element_count == count
            && elems.get(&resource.binding) == Some(&ScalarType::F32)
    };
    let mut bindings = BTreeMap::new();
    let inputs = std::iter::once((call.input, Role::Input, full)).chain(
        call.upstream
            .map(|upstream| (upstream, Role::Upstream, rows)),
    );
    for (operand, role, count) in inputs {
        let Some(Slot::Local(local)) = slot_of_operand(operand) else {
            return Err(mismatch());
        };
        let mut resources = std::iter::once(&sig.input)
            .chain(&sig.extra_inputs)
            .filter(|resource| resource.source_local == Some(local));
        let resource = resources.next().ok_or_else(mismatch)?;
        if resources.next().is_some()
            || !check(resource, MirKernelResourceAccess::Read, count)
            || bindings.insert(resource.binding, role).is_some()
        {
            return Err(mismatch());
        }
    }
    let output = &sig.output;
    if !check(
        output,
        MirKernelResourceAccess::Write,
        if plan.vjp { full } else { rows },
    ) || bindings.insert(output.binding, Role::Output).is_some()
    {
        return Err(mismatch());
    }
    let names = bindings
        .into_iter()
        .map(|(binding, role)| (role, buffer_name(binding)))
        .collect::<Vec<_>>();
    let bindings = names
        .iter()
        .map(|(role, name)| (*role, name.as_str()))
        .collect::<Vec<_>>();
    let build = if plan.vjp {
        build_vjp_strided_bound
    } else {
        build_strided_bound
    };
    let mut program = build(plan.outer, plan.width, plan.inner, &bindings, target)?;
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
