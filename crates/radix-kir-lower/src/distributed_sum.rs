//! Declared distributed sums (`MirFilumForm::Declared`): body analysis,
//! flat-term lowering, and operand construction for [`crate::grid_reduce`].
//!
//! Non-`thread` float sums inside a device kernel lower in MIR to
//! [`MirFilumForm::Declared`] and plan as
//! [`CollectionKernelPlan::DistributedSum`]. Rather than duplicating the fold
//! and tail machinery of [`crate::grid_recipe`] and [`crate::reduce_tail`],
//! this module lowers a declared sum into the same [`GridForm::Whole`] or
//! [`GridForm::Tail`] representation:
//!
//! * **Whole form** — one declared sum call (with optional extent, constant,
//!   and alias bindings) whose result is stored once to a single output cell or
//!   returned as the kernel's scalar result.
//! * **Tail form** — one declared sum call at the start of block 0 (preceded
//!   only by extent/constant bindings), writing its reduced value to the
//!   fold's `grid_reduced` scratch so [`crate::reduce_tail::lower_reduce_tail`]
//!   can lower the remaining single-lane kernel body.
//!
//! Forms outside this scope (non-sum, grouped, runtime-shaped sources,
//! function-term captures, non-parameter outer-local reads inside a flat term body,
//! or multiple reductions) are refused by name as [`LowerError::NotYet`].

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::grid_recipe::{
    GridForm, GridOperands, GridTerm, OutOperand, alias_chain, binding_slot, bound_extents,
    lower_captures, operand_local, output_index_from_place, refuse, shape,
};
use crate::grid_reduce::{ArgCoords, TERM_VAR_BASE, TermStage};
use crate::lane::ReduceValue;
use crate::product_recipe::Slot;
use crate::recipes::recipe_name;
use crate::scan::KEY_VAR_SPAN;
use radix_kir::{Expr, ScalarType, VarId};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFilumForm, MirFilumReduceOp, MirFunction, MirIntrinsic,
    MirKernelResourceAccess, MirKernelResourceKind, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirReduceOp, MirStatementKind, MirTemp, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
};
use std::collections::{BTreeMap, BTreeSet};

/// Analyze a declared distributed sum, preserving whole-form precedence over a tail.
///
/// # Errors
///
/// [`LowerError::NotYet`] for forms outside the declared-sum scope;
/// [`LowerError::Shape`] when the body or signature disagrees with the plan.
pub fn distributed_form(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridForm, LowerError> {
    match analyze_declared_operands(emission, plan, functions, context) {
        Ok(operands) => return Ok(GridForm::Whole(operands)),
        Err(LowerError::NotYet {
            recipe: "a declared distributed sum inside a larger kernel body",
        }) => {}
        Err(error) => return Err(error),
    }
    let refusal = refuse("a declared distributed sum inside a larger kernel body");
    let [block, rest_blocks @ ..] = emission.function.blocks.as_slice() else {
        return Err(refusal);
    };
    if block.id.0 != 0 {
        return Err(refusal);
    }
    let mut reduction = None;
    for (index, statement) in block.statements.iter().enumerate() {
        if let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
            && let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic
        {
            if reduce.form != MirFilumForm::Declared {
                return Err(refusal);
            }
            if reduction
                .replace((index, destination.clone(), call.args.as_slice(), reduce))
                .is_some()
            {
                return Err(refusal);
            }
        }
    }
    if rest_blocks.iter().any(|later| {
        later.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::ThreadReduce(_))
            )
        })
    }) {
        return Err(refusal);
    }
    let Some((at, destination, args, reduce)) = reduction else {
        return Err(refusal);
    };
    // Before the fold, only source extents and constants may be bound.
    for statement in &block.statements[..at] {
        let binding = match &statement.kind {
            MirStatementKind::Assign { value, .. } => matches!(
                value.kind,
                MirValueKind::TensorExtent { .. } | MirValueKind::Operand(MirOperand::Constant(_))
            ),
            _ => false,
        };
        if !binding {
            return Err(refusal);
        }
    }
    // A subsequent block is also a tail even when block zero ends at the call.
    if at + 1 == block.statements.len() && rest_blocks.is_empty() {
        return Err(refusal);
    }
    if !matches!(
        destination.base,
        MirPlaceBase::Local(_) | MirPlaceBase::Temp(_)
    ) || !destination.projections.is_empty()
    {
        return Err(refusal);
    }
    let mut operands = declared_operands_from(reduce, args, emission, functions, context)?;
    operands.out_index = OutOperand::Scratch;
    Ok(GridForm::Tail {
        operands,
        at: (0, at),
        destination,
    })
}

/// The reduced tensor's resource ordinal among the signature's storage buffers
/// in binding order.
#[must_use]
pub fn source_ordinal(emission: &KernelEmission, binding: u32) -> Option<usize> {
    emission
        .signature
        .resources_by_binding()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        .position(|resource| resource.binding == binding)
}

/// Analyze a declared distributed sum stored once or returned: the whole body
/// apart from extents, constants, its result aliases, one call and one store.
fn analyze_declared_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridOperands, LowerError> {
    let CollectionKernelPlan::DistributedSum(_) = plan else {
        return Err(refuse(recipe_name(plan)));
    };
    let fused = || refuse("a declared distributed sum inside a larger kernel body");
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let returned = match &block.terminator.kind {
        MirTerminatorKind::Return(None) => None,
        MirTerminatorKind::Return(Some(operand)) => Some(operand),
        _ => return Err(fused()),
    };
    let output_local = emission.signature.output.source_local;
    bound_extents(block.statements.iter(), output_local, fused)?;
    let mut constants: BTreeMap<Slot, i64> = BTreeMap::new();
    let mut call = None;
    let mut aliases: BTreeMap<Slot, MirOperand> = BTreeMap::new();
    let mut store = None;
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::TensorExtent { .. } => {}
                MirValueKind::Operand(MirOperand::Constant(constant)) => {
                    let slot = binding_slot(place, output_local).ok_or_else(fused)?;
                    if let MirConstant::Int(value) = constant
                        && constants
                            .insert(slot, *value)
                            .is_some_and(|bound| bound != *value)
                    {
                        return Err(fused());
                    }
                }
                MirValueKind::Operand(operand) => {
                    if matches!(place.base, MirPlaceBase::Local(local) if Some(local) == output_local)
                    {
                        if store.replace((place, operand)).is_some() {
                            return Err(fused());
                        }
                    } else {
                        let slot = binding_slot(place, output_local).ok_or_else(fused)?;
                        if aliases.insert(slot, operand.clone()).is_some() {
                            return Err(fused());
                        }
                    }
                }
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: runtime,
            } => match &runtime.intrinsic {
                MirIntrinsic::ThreadReduce(reduce) if reduce.form == MirFilumForm::Declared => {
                    if call.replace((destination, runtime, reduce)).is_some() {
                        return Err(fused());
                    }
                }
                _ => return Err(fused()),
            },
            _ => return Err(fused()),
        }
    }
    let (destination, runtime, reduce) =
        call.ok_or_else(|| shape("the kernel body holds no declared reduction"))?;
    let out_value = if let Some(returned) = returned {
        if store.is_some() {
            return Err(fused());
        }
        returned
    } else {
        store.as_ref().map(|(_, value)| *value).ok_or_else(fused)?
    };
    let Some(used) = alias_chain(out_value, destination, &aliases) else {
        return Err(fused());
    };
    if aliases.keys().any(|slot| !used.contains(slot)) {
        return Err(fused());
    }
    let mut operands = declared_operands_from(reduce, &runtime.args, emission, functions, context)?;
    operands.out_index = if returned.is_some() {
        OutOperand::Const(0)
    } else {
        let (place, _) = store.as_ref().ok_or_else(fused)?;
        let output_local =
            output_local.ok_or_else(|| shape("the output tensor has no source local"))?;
        output_index_from_place(
            emission,
            context,
            &emission.signature.output,
            place,
            &constants,
            output_local,
        )?
        .ok_or_else(fused)?
    };
    Ok(operands)
}

/// The operands of a declared distributed sum from its one declared call.
fn declared_operands_from(
    reduce: &MirFilumReduceOp,
    args: &[MirOperand],
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<GridOperands, LowerError> {
    if reduce.form != MirFilumForm::Declared {
        return Err(refuse("a distributed sum with another reduction form"));
    }
    if reduce.op != MirReduceOp::Sum {
        return Err(refuse("a declared distributed sum other than a sum"));
    }
    if reduce.group.is_some() {
        return Err(refuse("a grouped declared distributed sum"));
    }
    let [source, rest @ ..] = args else {
        return Err(shape("a declared distributed sum with no source"));
    };
    if !rest.is_empty() {
        return Err(refuse(
            "a declared distributed sum with a non-literal term argument",
        ));
    }
    let raw_source_local = operand_local(source)
        .ok_or_else(|| refuse("a declared distributed sum source that is not a tensor"))?;
    let source_local =
        radix_mir::abi::ParameterAliases::new(&emission.function).resolve(raw_source_local);
    let source_resource = emission
        .signature
        .resources_by_binding()
        .find(|resource| {
            resource.kind == MirKernelResourceKind::StorageBuffer
                && resource.source_local == Some(source_local)
        })
        .ok_or_else(|| refuse("a declared distributed sum source that is not a storage buffer"))?;
    if source_resource.access != MirKernelResourceAccess::Read {
        return Err(refuse(
            "a declared distributed sum source the kernel writes",
        ));
    }
    if source_resource.element_count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        return Err(refuse("a runtime-shaped declared distributed sum source"));
    }
    let rank = if reduce.coordinates.is_empty() {
        crate::lane::tensor_rank(&emission.function, context, Some(source_local))?
    } else {
        u8::try_from(reduce.coordinates.len())
            .map_err(|_| shape("too many reduction coordinates"))?
    };
    if rank == 0 {
        return Err(shape("a declared distributed sum over a rank-zero source"));
    }
    let term = lower_declared_term(reduce, emission, functions, context)?;
    Ok(GridOperands {
        retained_prefix: None,
        source_dims: None,
        ordered: reduce.ordered,
        declared_body: false,
        term,
        group: None,
        group_empty: None,
        group_captures: Vec::new(),
        cpu_only_group_key: false,
        cpu_only_group_copy: false,
        source: Some(source_resource.binding),
        input_record: false,
        virtual_domain: None,
        output: emission.signature.output.binding,
        op: reduce.op,
        out_index: OutOperand::Scratch,
        output_policy: crate::lane::tensor_cell_policy(
            &emission.function,
            context,
            emission.signature.output.source_local,
        )?,
        value: ReduceValue::of(context.types.as_table(), reduce.term_ty),
        rank,
        arg_coords: ArgCoords::Flat,
        preconditions: Vec::new(),
    })
}

/// The local type the kernel's flat declared term body names.
fn kernel_local_type(function: &MirFunction, local: MirLocalId) -> Option<MirType> {
    function
        .locals
        .iter()
        .find(|entry| entry.id == local)
        .map(|entry| entry.ty)
}

/// Whether `reduce`'s flat term body simply forwards `term_binder` to `term_result`.
fn is_identity_declared_term(reduce: &MirFilumReduceOp) -> bool {
    if reduce.term_body.is_empty() {
        return reduce.term_result == reduce.term_binder;
    }
    let [statement] = reduce.term_body.as_slice() else {
        return false;
    };
    matches!(
        &statement.kind,
        MirStatementKind::Assign { place, value }
            if place.base == MirPlaceBase::Local(reduce.term_result)
                && place.projections.is_empty()
                && matches!(
                    &value.kind,
                    MirValueKind::Operand(operand) if operand_local(operand) == Some(reduce.term_binder)
                )
    )
}

/// A synthetic helper for the flat declared term body: the coordinates and the
/// element binder and read-only kernel resources are its parameters, and the
/// body returns `term_result`.
fn declared_term_function(
    reduce: &MirFilumReduceOp,
    kernel: &MirFunction,
) -> Result<(MirFunction, Vec<MirOperand>), LowerError> {
    let span = kernel.span;
    let mut params = Vec::with_capacity(reduce.coordinates.len() + 1);
    for coordinate in &reduce.coordinates {
        let ty = kernel_local_type(kernel, coordinate.local)
            .ok_or_else(|| shape("a reduction coordinate with no local type"))?;
        params.push(MirParam {
            local: coordinate.local,
            name: coordinate.name,
            ty,
            mode: MirParamMode::Owned,
            span,
        });
    }
    let binder_ty = kernel_local_type(kernel, reduce.term_binder)
        .ok_or_else(|| shape("a reduction binder with no local type"))?;
    params.push(MirParam {
        local: reduce.term_binder,
        name: reduce.term_binder_name,
        ty: binder_ty,
        mode: MirParamMode::Owned,
        span,
    });
    let mut locals = Vec::new();
    let mut seen = BTreeSet::new();
    for param in &params {
        if !seen.insert(param.local) {
            continue;
        }
        locals.push(MirLocal {
            id: param.local,
            name: param.name,
            ty: param.ty,
            mutable: false,
            span,
        });
    }
    let mut temps = Vec::new();
    let mut seen_temps = BTreeSet::new();
    for statement in &reduce.term_body {
        let destination = match &statement.kind {
            MirStatementKind::Assign { place, .. } => Some(place),
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
            MirStatementKind::Construct { destination, .. } => Some(destination),
        };
        if let Some(place) = destination
            && matches!(place.base, MirPlaceBase::Local(local) if kernel.params.iter().any(|param| param.local == local))
        {
            return Err(refuse(
                "a declared distributed sum term writing a kernel parameter",
            ));
        }
        if let Some(place) = destination
            && place.projections.is_empty()
        {
            match place.base {
                MirPlaceBase::Local(local) => {
                    if !seen.insert(local) {
                        continue;
                    }
                    let ty = kernel_local_type(kernel, local)
                        .ok_or_else(|| shape("a term statement writing a local with no type"))?;
                    locals.push(MirLocal {
                        id: local,
                        name: None,
                        ty,
                        mutable: true,
                        span,
                    });
                }
                MirPlaceBase::Temp(temp) => {
                    if !seen_temps.insert(temp) {
                        continue;
                    }
                    let ty = kernel
                        .temps
                        .iter()
                        .find(|entry| entry.id == temp)
                        .map(|entry| entry.ty)
                        .ok_or_else(|| shape("a term statement writing a temp with no type"))?;
                    temps.push(MirTemp { id: temp, ty, span });
                }
            }
        }
    }
    // Only kernel parameters may cross the term boundary. Resource and
    // read-only checks are performed by the shared grid capture lowering.
    let foreign: BTreeSet<_> = reduce
        .term_body
        .iter()
        .flat_map(|statement| radix_mir::read_analysis::statement_read_locals(statement))
        .filter(|local| !seen.contains(local))
        .collect();
    if !seen.contains(&reduce.term_result) {
        return Err(refuse(
            "a declared distributed sum term referencing an outer local",
        ));
    }
    let mut captures = Vec::new();
    let mut capture_params = Vec::new();
    for local in foreign {
        let param = kernel
            .params
            .iter()
            .find(|param| param.local == local)
            .ok_or_else(|| refuse("a declared distributed sum term referencing an outer local"))?;
        captures.push(MirOperand::Place(MirPlace::local(local)));
        capture_params.push(param.clone());
        locals.push(MirLocal {
            id: local,
            name: param.name,
            ty: param.ty,
            mutable: false,
            span,
        });
    }
    capture_params.extend(params);
    let params = capture_params;
    Ok((
        MirFunction {
            id: kernel.id,
            source: None,
            name: None,
            params,
            locals,
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: reduce.term_body.clone(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        reduce.term_result,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: reduce.term_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
        captures,
    ))
}

/// Lower a declared term body over its coordinates and element binder.
fn lower_declared_term(
    reduce: &MirFilumReduceOp,
    emission: &KernelEmission,
    functions: &[MirFunction],
    context: &MirValidationContext<'_>,
) -> Result<Option<GridTerm>, LowerError> {
    if reduce.term_captures.is_some() {
        return Err(refuse("a declared distributed sum term that is a function"));
    }
    if is_identity_declared_term(reduce) {
        return Ok(None);
    }
    if reduce.term_body.is_empty() {
        return Err(refuse("a declared distributed sum term with no body"));
    }
    let coord_count = u32::try_from(reduce.coordinates.len())
        .map_err(|_| shape("too many reduction coordinates"))?;
    let (helper, captured) = declared_term_function(reduce, &emission.function)?;
    let (captures, mut args) = lower_captures(&helper, &captured, emission, context)?;
    if captures
        .iter()
        .any(|capture| !matches!(capture, crate::grid_reduce::TermCapture::Tensor { .. }))
    {
        return Err(refuse(
            "a declared distributed sum term capturing a non-tensor parameter",
        ));
    }
    let coords: Vec<VarId> = (0..coord_count)
        .map(|axis| VarId(TERM_VAR_BASE + axis))
        .collect();
    let element = VarId(TERM_VAR_BASE + coord_count);
    args.extend(coords.iter().map(|var| crate::lane::TermParam::Scalar {
        expr: Expr::Var(*var),
        scalar: Some(ScalarType::U64),
    }));
    args.push(crate::lane::TermParam::Scalar {
        expr: Expr::Var(element),
        scalar: None,
    });
    let term = crate::lane::lower_term(
        &helper,
        functions,
        &emission.signature,
        context,
        args,
        // Declared terms use the same staged grid lowering as helper terms.
        // Faulting reads stay in the per-element terms stage and retain its fault record.
        true,
        TERM_VAR_BASE + coord_count + 1,
    )
    .map_err(|_| refuse("a declared distributed sum term the term lowering does not take"))?;
    if term.vars >= KEY_VAR_SPAN {
        return Err(refuse("a grid reduction term that is too large"));
    }
    if !matches!(term.scalar, ScalarType::F32 | ScalarType::F64) {
        return Err(refuse(
            "a declared distributed sum term that is not a float",
        ));
    }
    let element_scalar = term
        .params
        .last()
        .copied()
        .flatten()
        .ok_or_else(|| shape("the term's element parameter is missing"))?;
    Ok(Some(GridTerm {
        stage: TermStage {
            coords,
            element,
            element_scalar,
            element_lanes: 1,
            block: term.block,
            value: term.value,
            value_scalar: term.scalar,
            captures,
        },
    }))
}

#[cfg(test)]
#[path = "distributed_sum_test.rs"]
mod tests;
