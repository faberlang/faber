//! Two-stage device recipe for routed expert contraction.

use crate::row_stats::min;
use crate::scatter_add::{SCATTER_ADD_LANES, validate_id, widen_id};
use crate::{LowerError, RefusalClass};
use radix_kir::build::expr::{
    add, and, convert, div, eq, extract, group_x, index, lit_float, lit_u64, lt, mul, or, rem,
    thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, KernelTier, Launch, OwnedWrite, Program, ScalarType, Size, StageSpan,
    Target, WriteTarget,
};

/// Runtime bindings and dimensions in canonical bank, ids, gates, x order.
///
/// The caller must ensure the buffers have the ruled tensor shapes and that
/// matching dynamic dimensions agree. Runtime extents are read from the bank
/// and ids buffers; their values and all derived buffer sizes must be valid
/// for the dispatch. Ids and gates are never materialized on the host.
#[derive(Debug, Clone)]
pub struct RoutedSpec {
    pub name: String,
    pub bank: String,
    pub ids: String,
    pub gates: String,
    pub x: String,
    pub output: String,
    /// E, T, K, Out, In.
    pub extents: [Size; 5],
    pub elem: ScalarType,
    pub signed_ids: bool,
    pub determinism: Determinism,
}

/// Construct validation and single-writer accumulation stages.
///
/// # Errors
/// Refuses unsupported element types, zero literal dimensions,
/// noncanonical runtime extents, duplicate bindings, and invalid targets.
pub fn build(spec: &RoutedSpec, target: &Target, tier: KernelTier) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    };
    if !matches!(spec.elem, ScalarType::F32 | ScalarType::F64)
        || target.max_workgroup == 0
        || spec.extents.iter().any(|s| matches!(s, Size::Literal(0)))
    {
        return Err(shape(
            "invalid routed contraction dimensions or element type",
        ));
    }
    let names = [&spec.bank, &spec.ids, &spec.gates, &spec.x, &spec.output];
    if names.iter().enumerate().any(|(n, name)| {
        names[..n]
            .iter()
            .enumerate()
            .any(|(earlier, previous)| *previous == *name && !(earlier == 2 && n == 3))
    }) {
        return Err(shape("duplicate routed contraction buffer binding"));
    }
    let axes = [
        (&spec.bank, 0),
        (&spec.ids, 0),
        (&spec.ids, 1),
        (&spec.bank, 1),
        (&spec.bank, 2),
    ];
    for (size, (expected_buffer, expected_axis)) in spec.extents.iter().zip(axes) {
        match size {
            Size::Literal(n) if *n > 0 => {}
            Size::Extent { buffer, axis }
                if buffer == expected_buffer && *axis == expected_axis => {}
            _ => return Err(shape("invalid routed contraction extent")),
        }
    }
    for dimensions in [&[0, 3, 4][..], &[1, 2], &[1, 4], &[1, 3]] {
        // Unknown extents are positive and therefore at least one.
        let mut minimum_bytes = u64::from(spec.elem.size_bytes());
        for &axis in dimensions {
            if let Size::Literal(n) = spec.extents[axis] {
                minimum_bytes = minimum_bytes
                    .checked_mul(n)
                    .ok_or_else(|| shape("routed buffer byte size overflows"))?;
            }
        }
    }
    let lanes = SCATTER_ADD_LANES.min(target.max_workgroup);
    let ids_ty = if spec.signed_ids {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let [e, t, k, o, i] = &spec.extents;
    let mut validate = KernelBuilder::new(&format!("{}.routed.validate_ids", spec.name));
    validate.buffer(&spec.bank, spec.elem, Access::Read);
    let ids = validate.buffer(&spec.ids, ids_ty, Access::Read);
    let experts = convert(
        extent_expr(&mut validate, e).ok_or_else(|| shape("invalid routed contraction extent"))?,
        ScalarType::U64,
    );
    let tokens = convert(
        extent_expr(&mut validate, t).ok_or_else(|| shape("invalid routed contraction extent"))?,
        ScalarType::U64,
    );
    let slots = convert(
        extent_expr(&mut validate, k).ok_or_else(|| shape("invalid routed contraction extent"))?,
        ScalarType::U64,
    );
    let out = convert(
        extent_expr(&mut validate, o).ok_or_else(|| shape("invalid routed contraction extent"))?,
        ScalarType::U64,
    );
    let input = convert(
        extent_expr(&mut validate, i).ok_or_else(|| shape("invalid routed contraction extent"))?,
        ScalarType::U64,
    );
    let empty = or(
        or(
            eq(experts.clone(), lit_u64(0)),
            eq(tokens.clone(), lit_u64(0)),
        ),
        or(
            eq(slots.clone(), lit_u64(0)),
            or(eq(out, lit_u64(0)), eq(input, lit_u64(0))),
        ),
    );
    let count = validate.bind(mul(tokens, slots));
    let idx = validate.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            lit_u64(u64::from(lanes)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    validate.if_then(and(eq(idx.clone(), lit_u64(0)), empty), |kb| {
        kb.fault(radix_kir::FAULT_FATAL_BOUNDS, None);
    });
    validate.if_then(lt(idx.clone(), count), |kb| {
        validate_id(kb, ids.load(idx), spec.signed_ids, experts)
    });

    let mut kernel = KernelBuilder::new(&format!("{}.routed.accumulate", spec.name));
    let bank = kernel.buffer(&spec.bank, spec.elem, Access::Read);
    let ids = kernel.buffer(&spec.ids, ids_ty, Access::Read);
    let gates = kernel.buffer(&spec.gates, spec.elem, Access::Read);
    let x = if spec.x == spec.gates {
        gates.clone()
    } else {
        kernel.buffer(&spec.x, spec.elem, Access::Read)
    };
    let output = kernel.buffer(&spec.output, spec.elem, Access::Write);
    let experts =
        extent_expr(&mut kernel, e).ok_or_else(|| shape("invalid routed contraction extent"))?;
    let experts = kernel.bind(convert(experts, ScalarType::U64));
    let tokens =
        extent_expr(&mut kernel, t).ok_or_else(|| shape("invalid routed contraction extent"))?;
    let tokens = kernel.bind(convert(tokens, ScalarType::U64));
    let slots =
        extent_expr(&mut kernel, k).ok_or_else(|| shape("invalid routed contraction extent"))?;
    let slots = kernel.bind(convert(slots, ScalarType::U64));
    let outputs =
        extent_expr(&mut kernel, o).ok_or_else(|| shape("invalid routed contraction extent"))?;
    let outputs = kernel.bind(convert(outputs, ScalarType::U64));
    let inputs =
        extent_expr(&mut kernel, i).ok_or_else(|| shape("invalid routed contraction extent"))?;
    let inputs_u = kernel.bind(convert(inputs.clone(), ScalarType::U64));
    let total = kernel.bind(mul(tokens, outputs.clone()));
    let window = kernel.range("elements");
    let units = kernel.bind(index(div(
        add(total.clone(), lit_u64(u64::from(lanes) - 1)),
        lit_u64(u64::from(lanes)),
    )));
    let unit = kernel.bind(index(add(extract(window.clone(), 0), group_x())));
    let end = kernel.bind(min(extract(window, 1), units));
    let element = kernel.bind(add(
        mul(
            convert(unit.clone(), ScalarType::U64),
            lit_u64(u64::from(lanes)),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    kernel.if_then(and(lt(unit, end), lt(element.clone(), total)), |kb| {
        let token = kb.bind(div(element.clone(), outputs.clone()));
        let out = kb.bind(rem(element.clone(), outputs.clone()));
        let sum = kb.var(spec.elem, lit_float(spec.elem, 0.0));
        kb.for_range(lit_u64(0), slots.clone(), Size::lit(1), |kb, slot| {
            let slot = kb.bind(add(
                mul(token.clone(), slots.clone()),
                convert(slot, ScalarType::U64),
            ));
            let id = kb.bind(ids.load(slot.clone()));
            let (expert, negative) = widen_id(kb, id, spec.signed_ids);
            // The second stage must not access outside the bank even if the fault is pending.
            let valid = kb.bind(and(
                lt(expert.clone(), experts.clone()),
                radix_kir::build::expr::eq(negative, radix_kir::build::expr::lit_bool(false)),
            ));
            kb.if_then(valid, |kb| {
                let dot = kb.var(spec.elem, lit_float(spec.elem, 0.0));
                kb.for_range(lit_u64(0), inputs_u.clone(), Size::lit(1), |kb, input| {
                    let input = kb.bind(convert(input, ScalarType::U64));
                    let b = kb.bind(add(
                        mul(
                            add(mul(expert.clone(), outputs.clone()), out.clone()),
                            inputs_u.clone(),
                        ),
                        input.clone(),
                    ));
                    let xx = kb.bind(add(mul(token.clone(), inputs_u.clone()), input));
                    let term = kb.bind(mul(bank.load(b), x.load(xx)));
                    kb.assign(dot, add(dot.get(), term));
                });
                let term = kb.bind(mul(gates.load(slot), dot.get()));
                kb.assign(sum, add(sum.get(), term));
            });
        });
        kb.store(output.at(element), sum.get());
    });
    let count = Size::Mul(Box::new(t.clone()), Box::new(k.clone()));
    let total = Size::Mul(Box::new(t.clone()), Box::new(o.clone()));
    let groups = |n: Size| Size::DivCeil(Box::new(n), Box::new(Size::lit(u64::from(lanes))));
    let mut program = ProgramBuilder::new(&format!("{}.routed", spec.name), target, tier);
    program.determinism(spec.determinism);
    program.stage(
        validate.finish(),
        Launch::linear(
            Size::lit(u64::from(lanes)),
            Size::Max(Box::new(groups(count)), Box::new(Size::lit(1))),
        ),
    );
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(u64::from(lanes)), groups(total.clone())),
    );
    let bytes = u64::from(spec.elem.size_bytes());
    program.span(StageSpan::SplitWorkgroups {
        range: "elements".to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(spec.output.clone()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(bytes * u64::from(lanes)),
            total_bytes: Size::Mul(Box::new(Size::lit(bytes)), Box::new(total)),
        }],
        reads: Vec::new(),
    });
    Ok(program.build())
}

#[cfg(test)]
#[path = "routed_contraction_test.rs"]
mod tests;

fn extent_expr(kernel: &mut KernelBuilder, extent: &Size) -> Option<radix_kir::Expr> {
    match extent {
        Size::Literal(n) => Some(lit_u64(*n)),
        Size::Extent { buffer, axis } => {
            Some(convert(kernel.extent(buffer, *axis), ScalarType::U64))
        }
        _ => None,
    }
}

/// Lower an isolated routed MIR call using the buffers in its kernel signature.
///
/// # Errors
/// Refuses fused calls, inconsistent bindings, missing extent resources, and
/// unsupported element types.
pub fn lower_emission(
    name: &str,
    emission: &crate::KernelEmission,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    use crate::product_recipe::{Slot, slot_of_operand, slot_of_place};
    use radix_mir::{
        MirIntrinsic, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
        MirStatementKind, MirTerminatorKind, MirValueKind,
    };
    use radix_types::routed_contraction::RoutedAxis as AxisSize;
    let fused = || LowerError::NotYet {
        recipe: "a routed contraction inside a larger kernel body",
    };
    let shape = |reason| LowerError::Shape {
        reason,
        class: RefusalClass::Impossible,
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    // AIR and source lowering may forward parameters through whole-slot copies
    // before the call. Resolve only those copies; arbitrary computation or a
    // write to a parameter cannot be dropped by this isolated recipe.
    let mut aliases = std::collections::BTreeMap::new();
    for param in &emission.function.params {
        aliases.insert(Slot::Local(param.local), param.local);
    }
    let mut statements = block.statements.iter();
    let (destination, call) = loop {
        let statement = statements.next().ok_or_else(fused)?;
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let dst = slot_of_place(place).ok_or_else(fused)?;
                let MirValueKind::Operand(src) = &value.kind else {
                    return Err(fused());
                };
                let source = slot_of_operand(src).ok_or_else(fused)?;
                let local = *aliases.get(&source).ok_or_else(fused)?;
                if aliases.contains_key(&dst) {
                    return Err(fused());
                }
                aliases.insert(dst, local);
            }
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } => {
                break (destination, call);
            }
            _ => return Err(fused()),
        }
    };
    let MirIntrinsic::RoutedContraction(contract) = &call.intrinsic else {
        return Err(fused());
    };
    let [bank, ids, gates, x] = call.args.as_slice() else {
        return Err(shape("invalid routed contraction arity"));
    };
    let sig = &emission.signature;
    if !sig.extra_outputs.is_empty()
        || !sig.accumulation_buffers.is_empty()
        || sig.output.kind != MirKernelResourceKind::StorageBuffer
        || sig.output.access != MirKernelResourceAccess::Write
        || sig.output.role != MirKernelResourceRole::Output
    {
        return Err(fused());
    }
    let mut result = slot_of_place(destination).ok_or_else(fused)?;
    // Dropping the surrounding MIR is only sound when the call and its
    // forwarding copies never overwrite an input or an earlier alias.
    let mut written: std::collections::BTreeSet<_> = aliases.keys().copied().collect();
    if !written.insert(result) {
        return Err(fused());
    }
    for statement in statements {
        match &statement.kind {
            MirStatementKind::Assign { place, value } if matches!(&value.kind, MirValueKind::Operand(operand) if slot_of_operand(operand) == Some(result)) =>
            {
                result = slot_of_place(place).ok_or_else(fused)?;
                if !written.insert(result) {
                    return Err(fused());
                }
            }
            _ => return Err(fused()),
        }
    }
    if sig
        .output
        .source_local
        .is_some_and(|local| result != Slot::Local(local))
    {
        return Err(fused());
    }
    let MirTerminatorKind::Return(returned) = &block.terminator.kind else {
        return Err(fused());
    };
    if !match returned {
        Some(operand) => slot_of_operand(operand) == Some(result),
        None => matches!(result, Slot::Local(local) if sig.output.source_local == Some(local)),
    } {
        return Err(fused());
    }
    let resources: Vec<_> = std::iter::once(&sig.input)
        .chain(&sig.extra_inputs)
        .filter(|r| r.kind == MirKernelResourceKind::StorageBuffer)
        .collect();
    let mut bindings = [0; 4];
    for (index, operand) in [bank, ids, gates, x].into_iter().enumerate() {
        let slot = slot_of_operand(operand).ok_or_else(fused)?;
        let local = *aliases.get(&slot).ok_or_else(fused)?;
        let Some(resource) = resources
            .iter()
            .find(|resource| resource.source_local == Some(local))
        else {
            return Err(fused());
        };
        if resource.access != MirKernelResourceAccess::Read {
            return Err(fused());
        }
        bindings[index] = resource.binding;
    }
    if resources
        .iter()
        .any(|resource| !bindings.contains(&resource.binding))
    {
        return Err(fused());
    }
    let literal_product = |axes: &[usize]| -> Result<Option<u64>, LowerError> {
        if axes.iter().any(|&axis| {
            matches!(
                contract.extents[axis],
                AxisSize::Parameter(_) | AxisSize::Runtime
            )
        }) {
            return Ok(None);
        }
        axes.iter()
            .try_fold(1_u64, |product, &axis| {
                let AxisSize::Literal(n) = contract.extents[axis] else {
                    return Err(shape("unresolved routed resource count"));
                };
                product
                    .checked_mul(n)
                    .ok_or_else(|| shape("routed resource count overflows"))
            })
            .map(Some)
    };
    for (binding, axes) in bindings
        .into_iter()
        .zip([&[0, 3, 4][..], &[1, 2], &[1, 2], &[1, 4]])
    {
        let resource = resources
            .iter()
            .find(|resource| resource.binding == binding)
            .ok_or_else(fused)?;
        if literal_product(axes)?.is_some_and(|count| resource.element_count != count) {
            return Err(shape(
                "routed input resource count disagrees with its contract",
            ));
        }
    }
    if literal_product(&[1, 3])?.is_some_and(|count| sig.output.element_count != count) {
        return Err(shape(
            "routed output resource count disagrees with its contract",
        ));
    }
    let [bank, ids, gates, x] = bindings;
    let output = sig.output.binding;
    let elem = *elems.get(&bank).ok_or_else(fused)?;
    if [gates, x, output]
        .into_iter()
        .any(|binding| elems.get(&binding) != Some(&elem))
    {
        return Err(shape("routed float buffers have different elements"));
    }
    let signed_ids = match elems.get(&ids) {
        Some(ScalarType::I32) => true,
        Some(ScalarType::U32) => false,
        _ => return Err(shape("routed ids are not i32 or u32")),
    };
    let axes = [(bank, 0), (ids, 0), (ids, 1), (bank, 1), (bank, 2)];
    let mut extents = Vec::new();
    for (axis, (binding, dimension)) in contract.extents.iter().zip(axes) {
        extents.push(match axis {
            AxisSize::Literal(n) => Size::lit(*n),
            AxisSize::Parameter(_) | AxisSize::Runtime => {
                if !sig.extra_inputs.iter().any(|resource| {
                    resource.kind
                        == (MirKernelResourceKind::TensorAxisExtent {
                            tensor_binding: binding,
                            axis: dimension,
                        })
                }) {
                    return Err(shape("a routed runtime extent has no signature resource"));
                }
                Size::extent(&crate::recipes::buffer_name(binding), dimension as u8)
            }
        });
    }
    let spec = RoutedSpec {
        name: name.to_owned(),
        bank: crate::recipes::buffer_name(bank),
        ids: crate::recipes::buffer_name(ids),
        gates: crate::recipes::buffer_name(gates),
        x: crate::recipes::buffer_name(x),
        output: crate::recipes::buffer_name(output),
        extents: extents
            .try_into()
            .map_err(|_| shape("invalid routed extents"))?,
        elem,
        signed_ids,
        determinism,
    };
    build(&spec, target, tier)
}
