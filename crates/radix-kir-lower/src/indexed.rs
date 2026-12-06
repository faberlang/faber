//! KIR recipes for the explicit indexed MIR forms. Bounds validation is independent
//! of the output shape; the second stage owns one output cell per lane.

use crate::kernel_plan::{IndexedCall, IndexedMode, IndexedPlan, PlanDim, ScatterPolicy};
use crate::recipes::buffer_name;
use crate::row_stats::{computed, min, size_expr};
use crate::scatter_add::{SCATTER_ADD_LANES, scan_updates, validate_id};
use crate::{KernelEmission, LowerError, RefusalClass};
use radix_kir::build::expr::{
    add, and, bit_and, bitcast, convert, div, eq, extract, group_x, index, lit_u64, lt, mul, ne,
    or, rem, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, Expr, KernelTier, Launch, OwnedWrite, Program, ScalarType, Size,
    StageSpan, Target, WriteTarget,
};
use radix_mir::{
    MirCollectionOp, MirKernelResourceKind, MirStatementKind, MirTerminatorKind, MirValueKind,
};

pub(crate) fn is_indexed_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorIndexedGather | MirCollectionOp::TensorIndexedScatter
    )
}

fn shape(reason: &'static str) -> LowerError {
    LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    }
}

/// Validate the isolated body and bind the KIR program from its own signature.
///
/// # Errors
/// Refuses fused bodies, inconsistent bindings, or invalid typed recipe facts.
/// Target-specific support is checked by the KIR printers.
pub fn lower_kernel(
    name: &str,
    plan: &IndexedPlan,
    emission: &KernelEmission,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    check_operands(plan, emission, elems)?;
    build(name, plan, target, tier, determinism).map(|program| vec![program])
}

fn check_operands(
    plan: &IndexedPlan,
    emission: &KernelEmission,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
) -> Result<(), LowerError> {
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    let fused = || LowerError::NotYet {
        recipe: "an indexed operation inside a larger kernel body",
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    // Source lowering can retain a dead scalar copy of the compile-time axis.
    // It is not an operand of the recipe and is never a caller-visible write.
    let first = block
        .statements
        .iter()
        .take_while(|statement| {
            matches!(&statement.kind, MirStatementKind::Assign { place, value }
            if matches!(value.kind, MirValueKind::Operand(radix_mir::MirOperand::Constant(_)))
                && !radix_mir::read_analysis::place_is_read(&emission.function, place)
                && !matches!(slot_of_place(place), Some(Slot::Local(local))
                    if Some(local) == emission.signature.output.source_local))
        })
        .count();
    let [statement, tail @ ..] = &block.statements[first..] else {
        return Err(fused());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &statement.kind
    else {
        return Err(fused());
    };
    let call = IndexedCall::read(call)
        .ok_or_else(|| shape("invalid indexed gather or scatter operand contract"))?;
    if call.axis != plan.axis
        || call.scatter.map(|(_, policy)| policy)
            != match &plan.mode {
                IndexedMode::Gather => None,
                IndexedMode::Scatter { policy, .. } => Some(*policy),
            }
    {
        return Err(shape("indexed call axis or policy differs from its plan"));
    }
    let sig = &emission.signature;
    let mut result = slot_of_place(destination).ok_or_else(fused)?;
    for statement in tail {
        match &statement.kind {
            MirStatementKind::Assign { place, value } if matches!(&value.kind, MirValueKind::Operand(operand) if slot_of_operand(operand) == Some(result)) =>
            {
                result = slot_of_place(place).ok_or_else(fused)?;
            }
            _ => return Err(fused()),
        }
    }
    let MirTerminatorKind::Return(returned) = &block.terminator.kind else {
        return Err(fused());
    };
    let exposes_result = match returned {
        Some(operand) => slot_of_operand(operand) == Some(result),
        None => matches!(result, Slot::Local(local) if sig.output.source_local == Some(local)),
    };
    if !exposes_result {
        return Err(fused());
    }
    let mismatch = || shape("indexed operand bindings differ from the call");
    if !plan.matches_signature(sig) {
        return Err(mismatch());
    }
    let mut inputs = std::iter::once(&sig.input)
        .chain(&sig.extra_inputs)
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer);
    for (i, operand) in call.operands().enumerate() {
        let resource = inputs.next().ok_or_else(mismatch)?;
        let expected = if i == 1 { plan.ids } else { plan.elem };
        if !matches!(slot_of_operand(operand), Some(Slot::Local(local)) if resource.source_local == Some(local))
            || elems.get(&resource.binding) != Some(&expected)
        {
            return Err(mismatch());
        }
    }
    if elems.get(&sig.output.binding) != Some(&plan.elem) {
        return Err(mismatch());
    }
    for (binding, dims) in [(0, plan.base.as_slice()), (1, &[plan.id_count][..])] {
        for (axis, dim) in dims.iter().enumerate() {
            if dim.is_runtime()
                && !sig.extra_inputs.iter().any(|resource| {
                    resource.kind
                        == MirKernelResourceKind::TensorAxisExtent {
                            tensor_binding: binding,
                            axis: axis as u32,
                        }
                })
            {
                return Err(shape("indexed runtime extent has no signature resource"));
            }
        }
    }
    Ok(())
}

fn dim_size(dim: PlanDim, binding: u32, axis: u8) -> Size {
    match dim {
        PlanDim::Literal(n) => Size::lit(n),
        PlanDim::Runtime => Size::extent(&buffer_name(binding), axis),
    }
}

/// Shape fact used by the ID validator and by the CPU fault decoder.
#[must_use]
pub fn bounds_extent(plan: &IndexedPlan) -> Option<Size> {
    Some(dim_size(
        *plan.base.get(usize::from(plan.axis))?,
        0,
        plan.axis,
    ))
}

fn wide_size(kb: &mut KernelBuilder, size: &Size) -> Result<Expr, LowerError> {
    if let Size::Mul(a, b) = size {
        Ok(mul(wide_size(kb, a)?, wide_size(kb, b)?))
    } else {
        Ok(convert(size_expr(kb, size)?, ScalarType::U64))
    }
}

fn linear_lane(group: Expr, lanes: u32) -> Expr {
    add(
        mul(convert(group, ScalarType::U64), lit_u64(u64::from(lanes))),
        convert(thread_x(), ScalarType::U64),
    )
}

fn build(
    name: &str,
    plan: &IndexedPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    if !plan.valid() || target.max_workgroup == 0 {
        return Err(shape("invalid indexed plan or workgroup"));
    }
    let lanes = SCATTER_ADD_LANES.min(target.max_workgroup);
    let scatter = matches!(&plan.mode, IndexedMode::Scatter { .. });
    let name = format!(
        "{name}.{}",
        if scatter {
            "indexed_scatter"
        } else {
            "indexed_gather"
        }
    );
    let axis = usize::from(plan.axis);
    let extent = bounds_extent(plan).ok_or_else(|| shape("invalid indexed axis"))?;
    let count = dim_size(plan.id_count, 1, 0);
    let product = |start, end| {
        plan.base
            .iter()
            .enumerate()
            .take(end)
            .skip(start)
            .map(|(i, &dim)| dim_size(dim, 0, i as u8))
            .fold(Size::lit(1), Size::times)
    };
    let outer = product(0, axis);
    let inner = product(axis + 1, plan.base.len());
    let out_axis = if scatter { &extent } else { &count };
    let elements = outer.times(out_axis.clone()).times(inner.clone());
    // A literal zero grid is invalid KIR. One guarded group also handles
    // an empty runtime dimension without touching any buffer cells.
    let groups = |elements: Size| {
        elements
            .div_ceil(Size::lit(u64::from(lanes)))
            .max_of(Size::lit(1))
    };
    let signed = plan.ids == ScalarType::I32;
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(determinism);

    let mut kb = KernelBuilder::new(&format!("{name}.validate_ids"));
    let ids = kb.buffer(&buffer_name(1), plan.ids, Access::Read);
    if plan.base[axis].is_runtime() {
        kb.buffer(&buffer_name(0), plan.elem, Access::Read);
    }
    let extent_u = wide_size(&mut kb, &extent)?;
    let count_u = wide_size(&mut kb, &count)?;
    let lane = kb.bind(linear_lane(group_x(), lanes));
    kb.if_then(lt(lane.clone(), count_u), |kb| {
        validate_id(kb, ids.load(lane), signed, extent_u)
    });
    program.stage(
        kb.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), groups(count.clone())),
    );

    let mut kb = KernelBuilder::new(&format!("{name}.cells"));
    let base = kb.buffer(&buffer_name(0), plan.elem, Access::Read);
    let ids = kb.buffer(&buffer_name(1), plan.ids, Access::Read);
    let updates = scatter.then(|| kb.buffer(&buffer_name(2), plan.elem, Access::Read));
    let output_name = buffer_name(if scatter { 3 } else { 2 });
    let output = kb.buffer(&output_name, plan.elem, Access::Write);
    let extent_u = wide_size(&mut kb, &extent)?;
    let extent_u = kb.bind(extent_u);
    let out_axis_u = wide_size(&mut kb, out_axis)?;
    let out_axis_u = kb.bind(out_axis_u);
    let inner_u = wide_size(&mut kb, &inner)?;
    let inner_u = kb.bind(inner_u);
    let total_u = wide_size(&mut kb, &elements)?;
    let total_u = kb.bind(total_u);
    let count_word = size_expr(&mut kb, &count)?;
    let window = kb.range("elements");
    let group = kb.bind(index(add(extract(window.clone(), 0), group_x())));
    let full_groups = index(div(
        add(total_u.clone(), lit_u64(u64::from(lanes) - 1)),
        lit_u64(u64::from(lanes)),
    ));
    let live_group = lt(group.clone(), min(extract(window, 1), full_groups));
    let lane = kb.bind(linear_lane(group, lanes));
    kb.if_then(and(live_group, lt(lane.clone(), total_u)), |kb| {
        // The live guard makes both divisors positive even for a zero-sized tensor.
        let slice = kb.bind(div(lane.clone(), inner_u.clone()));
        let prefix = kb.bind(div(slice.clone(), out_axis_u.clone()));
        let row = kb.bind(rem(slice, out_axis_u));
        let col = kb.bind(rem(lane.clone(), inner_u.clone()));
        let offset = |width, id| {
            add(
                mul(add(mul(prefix.clone(), width), id), inner_u.clone()),
                col.clone(),
            )
        };
        if let (IndexedMode::Scatter { policy, .. }, Some(updates)) = (&plan.mode, updates) {
            let elem = plan.elem;
            let compute = if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
                ScalarType::F32
            } else {
                elem
            };
            let acc = kb.var(compute, computed(base.load(lane.clone()), elem, compute));
            scan_updates(kb, &ids, signed, count_word.clone(), row, |kb, t| {
                let src = kb.bind(offset(convert(count_word.clone(), ScalarType::U64), t));
                let update = kb.bind(computed(updates.load(src), elem, compute));
                let next = combine(*policy, compute, acc.get(), update);
                kb.assign(acc, next);
            });
            kb.store(output.at(lane), computed(acc.get(), compute, elem));
        } else {
            crate::gather::copy_indexed(kb, ids.load(row), signed, extent_u.clone(), |kb, id| {
                kb.store(output.at(lane), base.load(offset(extent_u, id)));
            });
        }
    });
    program.stage(
        kb.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), groups(elements.clone())),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: "elements".to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(output_name),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(u64::from(lanes) * u64::from(plan.elem.size_bytes())),
            total_bytes: elements.times(Size::lit(u64::from(plan.elem.size_bytes()))),
        }],
        reads: Vec::new(),
    });
    Ok(program.build())
}

fn combine(policy: ScatterPolicy, compute: ScalarType, current: Expr, update: Expr) -> Expr {
    match policy {
        ScatterPolicy::Overwrite => update,
        ScatterPolicy::Sum => add(current, update),
        ScatterPolicy::Product => mul(current, update),
        ScatterPolicy::Max | ScatterPolicy::Min => {
            let maximum = policy == ScatterPolicy::Max;
            let (a, b) = if maximum {
                (update.clone(), current.clone())
            } else {
                (current.clone(), update.clone())
            };
            let ordered = lt(a.clone(), b.clone());
            if !compute.is_float() {
                return select(ordered, current, update);
            }
            // IEEE minimum/maximum propagate NaN and distinguish the signs of zero.
            let bits = if compute == ScalarType::F64 {
                ScalarType::U64
            } else {
                ScalarType::U32
            };
            let sign = if compute == ScalarType::F64 {
                1_u64 << 63
            } else {
                1_u64 << 31
            };
            let mask = convert(lit_u64(sign), bits);
            let sign_bit = |value| bit_and(bitcast(value, bits), mask.clone());
            let tie = and(
                eq(current.clone(), update.clone()),
                lt(sign_bit(b), sign_bit(a)),
            );
            let ordered_value = select(or(ordered, tie), current.clone(), update.clone());
            let nan = or(
                ne(current.clone(), current.clone()),
                ne(update.clone(), update.clone()),
            );
            select(nan, add(current, update), ordered_value)
        }
    }
}
