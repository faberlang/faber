//! Backend-neutral synthesis and inspection of storage-buffer kernel signatures.
//!
//! This file maps a typed `MirFunction` to a `MirKernelSignature`: declared buffer and builtin
//! parameters, output resources, launch dimensions, and synthetic extent, scratch, and fault
//! bindings. It also provides assignment-copy alias lookup for identifying parameter-backed
//! storage after helper composition. Resource/layout admission lives in `abi/resource.rs`,
//! collection-operation launch rules in `abi/contract.rs`, and the signature model in
//! `abi/types.rs`.
//!
//! Callers supply well-formed MIR and its matching `MirValidationContext`, including semantic
//! types, layouts, record metadata, and current helper-index summaries. Named entry points also
//! need the interner that owns parameter symbols. Synthesis does not run general MIR validation
//! or establish shader-stage eligibility; accepting a signature is not proof that a target can
//! emit or execute the body. The next checks live in `device_program_plans`, with resource
//! reflection in `abi/reflection.rs` and device-program assembly in `device_program`.
//!
//! Shape selection precedes auxiliary-resource insertion. Declared indexed-view resources keep
//! their parameter positions; tuple-return outputs follow their inputs. Scratch, axis extents,
//! tensor counts, and the final fault record receive later bindings. Iteration through
//! `resources()` follows storage fields, not binding order; slot consumers use
//! `resources_by_binding()`. Runtime-shaped resource counts use `RUNTIME_SHAPED_ELEMENT_COUNT`,
//! not an allocation length, and the initial dispatch can be a one-invocation placeholder.
//!
//! Unsupported shapes, incompatible types/counts, missing required metadata, and checked size
//! overflows return `MirAbiError`; the final capacity check counts only `StorageBuffer`
//! resources. Optional runtime-count insertion instead leaves the static fallback when its
//! `u32` type is absent. These routines allocate metadata but do not mutate MIR or its arenas,
//! emit diagnostics, perform I/O, or launch work. Alias facts are cached within their lookup
//! object; signature mutators affect only the supplied signature.

use crate::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirFunction, MirIntrinsic,
    MirLayoutKind, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirScalarLayout, MirScanOp, MirStatementKind, MirTerminatorKind, MirType, MirValidationContext,
    MirValueKind,
};
use radix_lexer::Interner;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

use super::{
    CollectionOpContract, DEFAULT_KERNEL_RESOURCE_GROUP, DEFAULT_STORAGE_BUFFER_LIMIT,
    ERR_INDEXED_VIEW_REQUIRES_INPUT, ERR_INDEXED_VIEW_RETURNS_VACUUM,
    ERR_KERNEL_IO_ELEMENT_MISMATCH, ERR_KERNEL_PARAM_RETURN_MISMATCH,
    ERR_KERNEL_RESOURCE_BINDING_OVERFLOW, ERR_KERNEL_RESULT_TUPLE_REQUIRED,
    ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT, ERR_KERNEL_TENSOR_EXTENT_OPERAND,
    ERR_KERNEL_TENSOR_EXTENT_U32, MirAbiError, MirKernelBuiltin, MirKernelBuiltinInput,
    MirKernelBuiltinUsage, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize,
    RUNTIME_SHAPED_ELEMENT_COUNT, StorageBufferLimitRecord, apply_collection_op_contract,
    buffer_element_count, buffer_element_type, builtin_input_for_index_param,
    builtin_inputs_for_named_params, called_builtins_for_function, collection_op_contract,
    combined_builtin_dependencies, device_view_element_count, device_view_element_count_or_runtime,
    device_view_element_type, dispatch_size_for_1d_elements, genus_param_layout, is_vacuum,
    kernel_element_byte_width, kernel_has_collection_op, named_builtin_for_param,
    param_source_name, reject_kernel_matrix_abi, require_same_element_type, require_u32_index,
    result_tuple_count, storage_buffer_limit_error, vector_param_layout,
};

/// Shared admission facts and declared resource positions for indexed-view builders.
///
/// Positions exclude trailing builtin parameters. The caller must keep output positions
/// distinct and consistent with the declared parameter list; input binding allocation fills
/// the remaining positions in order.
struct IndexedViewKernelContext<'a> {
    /// Type/layout and helper facts from the same MIR program.
    validation: &'a MirValidationContext<'a>,
    /// Already classified builtin parameters, which consume no resource bindings.
    builtin_inputs: Vec<MirKernelBuiltinInput>,
    /// Symbol owner for names; `None` omits names and name-based builtin recognition.
    interner: Option<&'a Interner>,
    /// Whether host-owned, host-locus tensors may enter through this target boundary.
    allow_host_owned_tensor_entry: bool,
    /// Declared position of the output among the resource-bearing params.
    /// Every input resource binds at its declared position, skipping this
    /// slot, so the binding index is the parameter order (the dispatcher and
    /// the emitter agree on it). The positional `input*/output/index` shape
    /// puts the output after every input.
    output_position: u32,
    /// Declared positions of the further `mut` outputs of a lane-form kernel
    /// (`extra_outputs`, in declaration order). Empty for every other shape.
    extra_output_positions: Vec<u32>,
}

/// Return the zero-based input ordinal's declared binding, skipping all output positions.
///
/// Output positions need not be consecutive. Refuse an ordinal or binding that cannot fit
/// `u32` rather than wrapping and aliasing a previously assigned resource.
fn input_binding(
    ordinal: usize,
    output_position: u32,
    extra_output_positions: &[u32],
) -> Result<u32, MirAbiError> {
    let ordinal = u32::try_from(ordinal)
        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
    let mut remaining = ordinal;
    let mut position = 0u32;
    loop {
        let is_output = position == output_position || extra_output_positions.contains(&position);
        if !is_output {
            if remaining == 0 {
                return Ok(position);
            }
            remaining -= 1;
        }
        position = position
            .checked_add(1)
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
    }
}

/// Whether any parameter carries the compiler-internal `Lane` mode.
///
/// This selects lane-specific ABI rules; it does not validate the lane domain or body.
fn is_lane_form(function: &MirFunction) -> bool {
    function
        .params
        .iter()
        .any(|param| param.mode == MirParamMode::Lane)
}

/// Require equal tensor element types, except for a dense matmul's BF16 left input with
/// an F32 output when `allow_bf16_left` is set.
///
/// The caller enables that exception only for the first input. This check recognizes the
/// operation and scalar layouts; it does not validate the matmul operand shapes.
fn require_indexed_element_compatibility(
    function: &MirFunction,
    input_element_ty: MirType,
    output_element_ty: MirType,
    validation: &MirValidationContext<'_>,
    allow_bf16_left: bool,
) -> Result<(), MirAbiError> {
    let is_bf16_left = allow_bf16_left
        && kernel_has_collection_op(function, |op| {
            matches!(op, crate::MirCollectionOp::TensorMatMul)
        })
        && matches!(
            validation.layouts.layout_for_type(input_element_ty),
            Ok(layout) if matches!(layout.kind, MirLayoutKind::Scalar(MirScalarLayout::Bf16))
        )
        && matches!(
            validation.layouts.layout_for_type(output_element_ty),
            Ok(layout) if matches!(layout.kind, MirLayoutKind::Scalar(MirScalarLayout::F32))
        );
    if is_bf16_left {
        Ok(())
    } else {
        require_same_element_type(input_element_ty, output_element_ty, validation)
    }
}

/// Recognize a direct `tensor<u32, ...>` parameter used as a gather's second operand.
///
/// Gather ids select table rows rather than flowing elementwise into the result, so this
/// predicate exempts them from output-element compatibility. It checks the semantic tensor
/// element and an unprojected parameter-local operand, not rank, aliases, or result shape;
/// the gather contract owns those additional checks.
fn is_gather_ids_param(
    function: &MirFunction,
    param: &MirParam,
    validation: &MirValidationContext<'_>,
) -> bool {
    let is_u32_tensor = matches!(
        validation.types.get(param.ty.semantic_id()),
        Type::Tensor(element, _)
            if matches!(
                validation.types.get(*element),
                Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32)
            )
    );
    if !is_u32_tensor {
        return false;
    }
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            if crate::collection_ops::statement_collection_op(statement)
                != Some(crate::MirCollectionOp::TensorGather)
            {
                return false;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return false;
            };
            matches!(
                call.args.get(1),
                Some(MirOperand::Place(place))
                    if place.projections.is_empty()
                        && place.base == MirPlaceBase::Local(param.local)
            )
        })
}

/// Host-visible name of the optional per-dispatch `u32` element-count channel.
///
/// The count is independent of each payload resource's element type and byte width.
const RUNTIME_EXTENT_RESOURCE_NAME: &str = "runtime_extent";

/// Construct a read-only, count-one runtime-extent resource at a caller-assigned binding.
///
/// `extent_ty` must be the existing semantic `u32` type in the signature's type table.
/// The synthetic resource has no source local and uses the host-visible extent name.
fn runtime_extent_resource(binding: u32, extent_ty: TypeId) -> MirKernelResource {
    MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding,
        kind: MirKernelResourceKind::RuntimeExtent,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: MirType::semantic(extent_ty),
        element_count: 1,
        source_local: None,
        source_name: Some(RUNTIME_EXTENT_RESOURCE_NAME.to_owned()),
        reduced_projection: None,
    }
}

/// Find one past the highest occupied binding, or zero for an empty resource sequence.
///
/// Auxiliary appenders use the maximum rather than iterator position because an output can
/// precede an input in declaration order. Callers must leave room for the unchecked `u32`
/// increment; this helper does not turn binding exhaustion into an ABI error.
fn next_free_binding(signature: &MirKernelSignature) -> u32 {
    signature
        .resources()
        .map(|resource| resource.binding)
        .max()
        .map_or(0, |binding| binding + 1)
}

/// Read rank from a tensor's index expression in its owning type table.
///
/// A tuple contributes one axis per entry; scalar-shaped index expressions denote one axis.
/// `None` means inference or an unspecified shape leaves the rank unknown, not rank zero.
fn scan_tensor_rank(shape: radix_types::IndexId, types: &TypeTable) -> Option<usize> {
    Some(match types.get_index(shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.len(),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Divide { .. } => 1,
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => return None,
    })
}

/// Find a tensor shape through access markers and aliases.
///
/// The returned index belongs to `validation.types`; `None` means the peeled type is not a
/// tensor. This is a semantic lookup, not device-layout admission.
fn scan_tensor_shape(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Option<radix_types::IndexId> {
    let ty = validation.types.peel_access_marker(ty.semantic_id()).1;
    match validation.types.get(ty) {
        Type::Tensor(_, shape) => Some(*shape),
        Type::Alias(_, inner) => scan_tensor_shape(MirType::semantic(*inner), validation),
        _ => None,
    }
}

/// Compute a scan's flat cell count without rejecting a literal empty tensor.
///
/// A known zero axis wins even when another axis is runtime-sized. Otherwise an unresolved
/// extent yields `RUNTIME_SHAPED_ELEMENT_COUNT`; a fully known shape is multiplied with
/// overflow checking. Non-tensors, invalid dimensions, and `u64` overflow are ABI errors.
/// The scan signature separately keeps empty or runtime dispatch at a nonzero placeholder.
fn scan_tensor_element_count(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<u64, MirAbiError> {
    let shape = scan_tensor_shape(ty, validation)
        .ok_or_else(|| MirAbiError::new("scan source/return must be a tensor"))?;
    let axes: Vec<radix_types::IndexId> = match validation.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.clone(),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Divide { .. } => vec![shape],
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
            return Ok(RUNTIME_SHAPED_ELEMENT_COUNT);
        }
    };
    let extents = axes
        .iter()
        .map(|axis| {
            radix_types::evaluate_index_dimension(*axis, &validation.types)
                .map_err(|error| MirAbiError::new(format!("scan tensor extent: {error:?}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if extents.contains(&Some(0)) {
        return Ok(0);
    }
    if extents.iter().any(Option::is_none) {
        return Ok(RUNTIME_SHAPED_ELEMENT_COUNT);
    }
    extents
        .into_iter()
        .flatten()
        .try_fold(1_u64, u64::checked_mul)
        .ok_or_else(|| MirAbiError::new("scan tensor element count overflows u64"))
}

/// Add a host-supplied element count for scalar-shaped or runtime elementwise signatures.
///
/// Without this channel a static count of one would discard later host-dispatched
/// invocations at the bounds guard. A runtime whole-tensor output form also needs the live
/// count because its dispatch is initially a placeholder and launches may be rounded up.
///
/// Whole-grid reductions and scans are excluded even for singleton shapes: their scratch
/// and staged launch rules must not acquire an extra positional count binding here.
/// Other collection operations are excluded unless the body is a runtime elementwise
/// output form with no collection-operation dispatch contract. Remaining signatures qualify
/// only when both primary input and output counts are one.
///
/// The frozen type table is never extended. If it has no `u32` carrier, leave the signature
/// unchanged so consumers retain the static guard fallback. This helper does not deduplicate
/// an existing channel; each signature builder calls it at most once.
fn maybe_append_runtime_extent(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) {
    // Singleton collectives still use staged scratch bindings; an elementwise count
    // channel here would shift the resources expected by those stages.
    if grid_reduce_node(function).is_some() || scan_node(function).is_some() {
        return;
    }
    let runtime_shaped = signature
        .resources()
        .any(MirKernelResource::is_runtime_shaped);
    // Runtime tensor arithmetic needs the live count only on the per-element output
    // route. A collection dispatch contract or another execution shape owns its own bounds.
    let elementwise_runtime = runtime_shaped
        && matches!(collection_op_contract(function, validation), Ok(None))
        && MirKernelSignature::is_elementwise_output_form(function, validation);
    if kernel_has_collection_op(function, |_| true) && !elementwise_runtime {
        return;
    }
    if !elementwise_runtime
        && (signature.input.element_count != 1 || signature.output.element_count != 1)
    {
        return;
    }
    let Some(extent_ty) = validation
        .types
        .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
    else {
        return;
    };
    let binding = next_free_binding(signature);
    signature
        .extra_inputs
        .push(runtime_extent_resource(binding, extent_ty));
}

/// Find the first whole-grid reduction with a local-place source in statement order.
///
/// Return the borrowed node and its assignment-copy-resolved source local. `None` means
/// no matching runtime call has that operand form. The local is not checked to be a
/// parameter here, and source projections are not inspected; validated operand forms and
/// the selected collective's identity are the caller's responsibility.
pub(crate) fn grid_reduce_node(
    function: &MirFunction,
) -> Option<(&crate::MirFilumReduceOp, MirLocalId)> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            let crate::MirIntrinsic::FilumReduce(filum) = &call.intrinsic else {
                return None;
            };
            if filum.form != crate::MirFilumForm::Grid {
                return None;
            }
            let Some(MirOperand::Place(place)) = call.args.first() else {
                return None;
            };
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            Some((filum, ParameterAliases::new(function).resolve(local)))
        })
}

/// List kernel tensor parameters that need bounds-fault support for grid-reduction helpers.
///
/// The function and `validation.grid_reduce_helper_indexes` must describe the same composed
/// MIR program. For a whole-grid reduction's validated operand layout, term captures are
/// visited before grouped-key captures, in operand order. Unprojected local captures are
/// resolved through assignment copies and kept only when their root is a direct tensor
/// parameter. Each parameter appears once, at its first qualifying capture.
///
/// A known helper summary selects captures with unproven indexing; a missing summary or
/// nonconstant helper operand conservatively selects every tensor capture. An empty vector
/// means no qualifying reduction/captures or no helper reads requiring slots. This is not
/// a general call-graph or alias analysis. Consumers use the order for helper fault slots
/// and tensor-count resources, so the summary must be refreshed after MIR changes.
/// The selected grid node must correspond to the first `FilumReduce` call: node discovery
/// filters for grid form, but capture lookup uses that first call's operands.
#[must_use]
pub fn grid_reduce_helper_tensors(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Vec<MirLocalId> {
    let Some((filum, _)) = grid_reduce_node(function) else {
        return Vec::new();
    };
    let Some(call) = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, crate::MirIntrinsic::FilumReduce(_)) =>
            {
                Some(call)
            }
            _ => None,
        })
    else {
        return Vec::new();
    };
    let args = &call.args;
    let key_operands: usize = filum.group.as_ref().map_or(0, |group| {
        group.keys.iter().map(|key| key.captures as usize + 1).sum()
    });
    // Helpers follow their captures in the validated operand layout. Locate the term
    // run from the tail so grouped keys do not change which captures belong to it.
    let mut runs = Vec::new();
    if let Some(captures) = filum.term_captures {
        let captures = captures as usize;
        if let Some(function_at) = args.len().checked_sub(key_operands + 1)
            && let Some(start) = function_at.checked_sub(captures)
        {
            runs.push((start, captures));
        }
    }
    if let Some(group) = &filum.group {
        let mut at = args.len().saturating_sub(key_operands);
        for key in &group.keys {
            runs.push((at, key.captures as usize));
            at += key.captures as usize + 1;
        }
    }
    let aliases = ParameterAliases::new(function);
    let mut tensors = Vec::new();
    for (start, count) in runs {
        let indexed = match args.get(start + count) {
            Some(MirOperand::Constant(crate::MirConstant::Function(id))) => {
                validation.grid_reduce_helper_indexes.get(id)
            }
            _ => None,
        };
        for (capture, operand) in args.iter().skip(start).take(count).enumerate() {
            if let Some(indexed) = indexed
                && !indexed.iter().any(|position| *position as usize == capture)
            {
                continue;
            }
            let MirOperand::Place(place) = operand else {
                continue;
            };
            let MirPlaceBase::Local(local) = place.base else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let local = aliases.resolve(local);
            let is_tensor_param = function.params.iter().any(|param| {
                param.local == local
                    && matches!(
                        validation.types.get(param.ty.semantic_id()),
                        Type::Tensor(..)
                    )
            });
            if is_tensor_param && !tensors.contains(&local) {
                tensors.push(local);
            }
        }
    }
    tensors
}

/// Find the first scan with a local-place source in statement order.
///
/// Return the borrowed node and its assignment-copy-resolved source local, or `None` when
/// no call has that form. As with `grid_reduce_node`, this does not check parameter
/// membership or projections; subsequent signature admission checks the source parameter.
pub(crate) fn scan_node(function: &MirFunction) -> Option<(&MirScanOp, MirLocalId)> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            let crate::MirIntrinsic::Scan(scan) = &call.intrinsic else {
                return None;
            };
            let Some(MirOperand::Place(place)) = call.args.first() else {
                return None;
            };
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            Some((scan, ParameterAliases::new(function).resolve(local)))
        })
}

/// Describe the byte layout of one scan summary, shared by all stages.
///
/// Count/all/any use an existing `u32` carrier; other operations use the result element.
/// `GridReducePartialLayout::for_op` adds operation-specific state such as an extrema's
/// seen flag. Scalar widths without an explicit kernel width use four bytes.
///
/// # Errors
/// Return `MirAbiError` if the required `u32` carrier is absent or the selected summary
/// type's layout is unavailable or nonscalar.
pub(crate) fn scan_partial_layout(
    scan: &MirScanOp,
    validation: &MirValidationContext<'_>,
) -> Result<crate::kernel_plan::GridReducePartialLayout, MirAbiError> {
    let partial_ty = scan_partial_type(scan, validation)?;
    let value_bytes = match validation.layouts.layout_for_type(partial_ty) {
        Ok(layout) => match layout.kind {
            MirLayoutKind::Scalar(scalar) => {
                u32::from(kernel_element_byte_width(scalar).unwrap_or(4))
            }
            _ => return Err(MirAbiError::new("scan result element is not scalar")),
        },
        Err(_) => {
            return Err(MirAbiError::new(
                "scan result element layout is unavailable",
            ));
        }
    };
    Ok(crate::kernel_plan::GridReducePartialLayout::for_op(
        scan.op,
        value_bytes,
        scan.rank,
    ))
}

/// Append dispatcher-owned scan prefix and summary scratch after declared resources.
///
/// Without a scan, leave the signature unchanged. Prefix capacity is represented by count zero
/// because the live source length determines allocation at dispatch; summary capacity is
/// the fixed partials cap times the literal group count. All stages share these bindings.
/// Reject empty/overflowing group counts, capacities outside `u32`, missing carriers, and
/// unavailable or nonscalar element layouts. Axis extents and fault resources follow later.
fn append_scan_scratch_resources(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let Some((scan, _)) = scan_node(function) else {
        return Ok(());
    };
    let group_count = scan.group.as_ref().map_or(Some(1_u64), |group| {
        group
            .axes
            .iter()
            .try_fold(1_u64, |count, axis| count.checked_mul(axis.extent))
    });
    let group_count = group_count.ok_or_else(|| MirAbiError::new("scan group count overflows"))?;
    if group_count == 0 {
        return Err(MirAbiError::new("scan group count is empty"));
    }
    let group_count =
        u32::try_from(group_count).map_err(|_| MirAbiError::new("scan group count exceeds u32"))?;
    let layout = scan_partial_layout(scan, validation)?;
    let partial_ty = scan_partial_type(scan, validation)?;
    let blocks_cap = crate::kernel_plan::GRID_REDUCE_PARTIALS_CAP;
    let partial_slots = u64::from(blocks_cap)
        .checked_mul(u64::from(group_count))
        .and_then(|slots| u32::try_from(slots).ok())
        .ok_or_else(|| MirAbiError::new("scan summary slot count overflows u32"))?;
    let element_bytes = match validation.layouts.layout_for_type(scan.result_element_ty) {
        Ok(layout) => match layout.kind {
            MirLayoutKind::Scalar(scalar) => {
                u32::from(kernel_element_byte_width(scalar).unwrap_or(4))
            }
            _ => return Err(MirAbiError::new("scan result element is not scalar")),
        },
        Err(_) => {
            return Err(MirAbiError::new(
                "scan result element layout is unavailable",
            ));
        }
    };
    let prefix_binding = next_free_binding(signature);
    signature.extra_inputs.push(MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding: prefix_binding,
        kind: MirKernelResourceKind::PrefixScratch { element_bytes },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty: scan.result_element_ty,
        // Live capacity comes from the source length and plan at dispatch.
        element_count: 0,
        source_local: None,
        source_name: None,
        reduced_projection: None,
    });
    let partial_binding = next_free_binding(signature);
    signature.extra_inputs.push(MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding: partial_binding,
        kind: MirKernelResourceKind::PartialsScratch {
            cap: partial_slots,
            element_bytes: layout.element_bytes(),
        },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty: partial_ty,
        element_count: u64::from(partial_slots),
        source_local: None,
        source_name: None,
        reduced_projection: None,
    });
    Ok(())
}

/// Select the summary carrier without extending the frozen type table.
///
/// Count and boolean scans require an existing `u32` type and fail if it is absent; all
/// other operations retain the scan's result element type. Layout admission is separate.
fn scan_partial_type(
    scan: &MirScanOp,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, MirAbiError> {
    if matches!(
        scan.op,
        crate::MirReduceOp::Count | crate::MirReduceOp::All | crate::MirReduceOp::Any
    ) {
        return validation
            .types
            .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
            .map(MirType::semantic)
            .ok_or_else(|| MirAbiError::new("scan boolean/count summary requires a u32 carrier"));
    }
    Ok(scan.result_element_ty)
}

/// Describe one whole-grid reduction partial, including operation-specific flags or indices.
///
/// Grouped sum uses its result element, grouped count requires an existing `u32` carrier,
/// and other cases use the term type. Missing, nonscalar, or unknown-width layouts retain
/// a four-byte width fallback here; success is not proof of scalar-layout admission.
///
/// # Errors
/// Return `MirAbiError` when coordinate rank exceeds `u8` or grouped count lacks its carrier.
pub(crate) fn grid_reduce_partial_layout(
    filum: &crate::MirFilumReduceOp,
    validation: &MirValidationContext<'_>,
) -> Result<crate::kernel_plan::GridReducePartialLayout, MirAbiError> {
    let rank = u8::try_from(filum.coordinates.len())
        .map_err(|_| MirAbiError::new("grid reduce rank exceeds 255"))?;
    let partial_ty = match (filum.group.as_ref(), filum.op) {
        (Some(group), crate::MirReduceOp::Sum) => group.result_element_ty,
        (Some(_), crate::MirReduceOp::Count) => MirType::semantic(
            validation
                .types
                .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
                .ok_or_else(|| MirAbiError::new("grouped count needs a u32 partial carrier"))?,
        ),
        _ => filum.term_ty,
    };
    let value_bytes = match validation.layouts.layout_for_type(partial_ty) {
        Ok(layout) => match layout.kind {
            MirLayoutKind::Scalar(scalar) => {
                u32::from(kernel_element_byte_width(scalar).unwrap_or(4))
            }
            _ => 4,
        },
        Err(_) => 4,
    };
    Ok(crate::kernel_plan::GridReducePartialLayout::for_op(
        filum.op,
        value_bytes,
        rank,
    ))
}

/// Append dispatcher-owned whole-grid partial scratch before axis extents and fault resources.
///
/// Without a grid reduction, leave the signature unchanged. The fixed partials cap is multiplied
/// by the literal bucket count (one when ungrouped), with checked `u64` multiplication and
/// `u32` slot admission. Carrier/rank errors from `grid_reduce_partial_layout` propagate.
fn append_partials_scratch_resource(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let Some((filum, _)) = grid_reduce_node(function) else {
        return Ok(());
    };
    let layout = grid_reduce_partial_layout(filum, validation)?;
    let group_count = filum
        .group
        .as_ref()
        .map_or(Some(1), |group| {
            group
                .dimensions
                .iter()
                .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
        })
        .ok_or_else(|| MirAbiError::new("grid reduction bucket count overflows"))?;
    let partial_slots = u64::from(crate::kernel_plan::GRID_REDUCE_PARTIALS_CAP)
        .checked_mul(group_count)
        .and_then(|slots| u32::try_from(slots).ok())
        .ok_or_else(|| MirAbiError::new("grid reduction partial slot count overflows u32"))?;
    let partial_ty = match (filum.group.as_ref(), filum.op) {
        (Some(group), crate::MirReduceOp::Sum) => group.result_element_ty,
        (Some(_), crate::MirReduceOp::Count) => MirType::semantic(
            validation
                .types
                .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
                .ok_or_else(|| MirAbiError::new("grouped count needs a u32 partial carrier"))?,
        ),
        _ => filum.term_ty,
    };
    let binding = next_free_binding(signature);
    signature.extra_inputs.push(MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding,
        kind: MirKernelResourceKind::PartialsScratch {
            cap: partial_slots,
            element_bytes: layout.element_bytes(),
        },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty: partial_ty,
        element_count: u64::from(partial_slots),
        source_local: None,
        source_name: None,
        reduced_projection: None,
    });
    Ok(())
}

/// Collect explicit tensor-extent operands for later parameter resolution and deduplication.
///
/// The visitor records repeated local/axis reads as encountered. Unsupported operand shapes
/// set a flag so signature admission can fail instead of silently omitting a needed binding.
struct TensorExtentReads {
    /// Unprojected local bases and zero-based axes, not yet alias-resolved or deduplicated.
    reads: Vec<(MirLocalId, u32)>,
    /// An extent operand was projected or not a local place; parameter membership is checked later.
    non_parameter_operand: bool,
}

impl crate::visit::MirVisitor for TensorExtentReads {
    /// Keep walking nested values so required extent bindings cannot escape collection.
    fn visit_value(&mut self, value: &crate::MirValue) {
        if let crate::MirValueKind::TensorExtent { tensor, axis } = &value.kind {
            match tensor {
                MirOperand::Place(place)
                    if place.projections.is_empty()
                        && matches!(place.base, MirPlaceBase::Local(_)) =>
                {
                    if let MirPlaceBase::Local(local) = place.base {
                        self.reads.push((local, *axis));
                    }
                }
                _ => self.non_parameter_operand = true,
            }
        }
        crate::visit::walk_value(self, value);
    }
}

/// How the statements of one function write a local, for
/// [`ParameterAliases`].
#[derive(Clone, Copy)]
enum AliasWrites {
    /// Exactly one assignment, a whole copy of this other local.
    Copy(MirLocalId),
    /// Any other write pattern: several assignments, a projected store, or a
    /// value that is not a whole-local copy.
    Other,
}

/// Lazy, function-local lookup of parameter roots through single-assignment copies.
///
/// Helper composition can bind a callee parameter by copying a caller local. Reusing one
/// lookup lets extent and index consumers recover that shared storage identity without
/// rescanning the function for every operand. The borrowed function cannot be mutated while
/// this lookup exists, and local IDs belong only to that function.
///
/// This is a syntactic scan of `Assign` statements, not control-flow, dominance, or general
/// mutation analysis: other statement kinds are not indexed. A chain stops at a parameter,
/// an absent/noncopy assignment, or a local with multiple assignments. Cycles are bounded
/// rather than reported as errors; callers must check that the returned root is a parameter
/// before treating it as an input buffer.
pub struct ParameterAliases<'a> {
    /// Immutable owner of the local-ID namespace and assignment facts.
    function: &'a MirFunction,
    /// Initialized only when resolution reaches a nonparameter local.
    writes: std::sync::OnceLock<handroll::FxHashMap<MirLocalId, AliasWrites>>,
}

impl<'a> ParameterAliases<'a> {
    /// Borrow a function for copy-chain resolution without scanning its statements yet.
    ///
    /// Reuse the result for several locals to share the lazily built assignment map. No types,
    /// interner, or validation context are needed, and the function is not modified.
    #[must_use]
    pub fn new(function: &'a MirFunction) -> Self {
        Self {
            function,
            writes: std::sync::OnceLock::new(),
        }
    }

    /// Cache whole-function assignment facts, counting projected stores as noncopy writes.
    ///
    /// Only one unprojected local-to-local `Assign` is traversable. A second assignment poisons
    /// the entry even if it repeats the same source, because the lookup does not prove which
    /// write reaches an individual use. Non-`Assign` destinations are outside this index.
    fn writes(&self) -> &handroll::FxHashMap<MirLocalId, AliasWrites> {
        self.writes.get_or_init(|| {
            let mut writes = handroll::FxHashMap::default();
            for statement in self.function.blocks.iter().flat_map(|b| &b.statements) {
                let crate::MirStatementKind::Assign { place, value } = &statement.kind else {
                    continue;
                };
                let MirPlaceBase::Local(target) = place.base else {
                    continue;
                };
                let copy = match &value.kind {
                    crate::MirValueKind::Operand(MirOperand::Place(source))
                        if place.projections.is_empty() && source.projections.is_empty() =>
                    {
                        match source.base {
                            MirPlaceBase::Local(source) => Some(source),
                            MirPlaceBase::Temp(_) => None,
                        }
                    }
                    _ => None,
                };
                let write = copy.map_or(AliasWrites::Other, AliasWrites::Copy);
                writes
                    .entry(target)
                    .and_modify(|seen| *seen = AliasWrites::Other)
                    .or_insert(write);
            }
            writes
        })
    }

    /// Follow whole-local assignment copies to a parameter or the point where tracing stops.
    ///
    /// Supply a local ID in the borrowed function's namespace. A parameter is returned
    /// immediately, without building the write map. An unassigned, multiply assigned, or
    /// noncopy-written local ends tracing; the result therefore need not be a parameter.
    /// Unknown IDs likewise return unchanged rather than producing an error.
    ///
    /// A hop bound derived from local and parameter counts guarantees termination on cycles;
    /// in that case the result is whichever local is reached at the bound, not a canonical
    /// cycle representative. Resolution initializes only this object's internal cache.
    #[must_use]
    pub fn resolve(&self, local: MirLocalId) -> MirLocalId {
        let function = self.function;
        let mut current = local;
        // A valid acyclic chain cannot exceed its local namespace. The same bound
        // prevents malformed cycles from hanging ABI synthesis.
        for _ in 0..function.locals.len() + function.params.len() {
            if function.params.iter().any(|param| param.local == current) {
                return current;
            }
            match self.writes().get(&current) {
                Some(AliasWrites::Copy(source)) => current = *source,
                _ => return current,
            }
        }
        current
    }
}

/// Append one count-one `u32` input per required tensor-parameter axis.
///
/// Explicit `TensorExtent` values and implicit matmul/gather runtime axes contribute reads;
/// scans additionally need every source axis and every tensor helper-capture axis. Resolve
/// local copies first, then deduplicate and sort by parameter declaration position and axis.
/// Every extent names its storage-buffer binding through `TensorAxisExtent`.
///
/// Reject unsupported operands, roots without parameter/storage resources, malformed scan
/// capture ranges, unknown capture ranks, and an absent `u32` carrier. With no required
/// reads, leave the signature unchanged. Earlier appends can remain if a later read fails;
/// the enclosing constructor discards that partially built signature on error.
fn append_tensor_extent_resources(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    use crate::visit::MirVisitor;
    let mut collected = TensorExtentReads {
        reads: Vec::new(),
        non_parameter_operand: false,
    };
    collected.visit_function(function);
    collect_matmul_runtime_reads(function, validation, &mut collected.reads);
    collect_gather_runtime_reads(function, validation, &mut collected.reads);
    if collected.non_parameter_operand {
        return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
    }
    let scan = scan_node(function);
    if collected.reads.is_empty() && scan.is_none() {
        return Ok(());
    }
    let aliases = ParameterAliases::new(function);
    let mut ordered = std::collections::BTreeSet::new();
    for (local, axis) in collected.reads {
        // A kernel composed from helpers binds each callee tensor parameter
        // with one copy of the caller's value; the extent is the caller
        // parameter's.
        let local = aliases.resolve(local);
        let Some(parameter) = function
            .params
            .iter()
            .position(|param| param.local == local)
        else {
            return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
        };
        ordered.insert((parameter, local, axis));
    }
    // A scan's shape belongs to its source even though the typed declaration
    // deliberately keeps the source/helper operands compact. Record each axis
    // extent explicitly so all three scan stages bind one identical ABI.
    if let Some((scan, local)) = scan {
        let parameter = function
            .params
            .iter()
            .position(|param| param.local == local)
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
        for axis in 0..u32::from(scan.rank) {
            ordered.insert((parameter, local, axis));
        }
        let call = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| {
                let crate::MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    return None;
                };
                matches!(&call.intrinsic, crate::MirIntrinsic::Scan(_)).then_some(call)
            })
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
        let term_captures = usize::try_from(scan.term_captures)
            .map_err(|_| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
        let term_end = 1_usize
            .checked_add(term_captures)
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
        for operand in call
            .args
            .get(1..term_end)
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?
        {
            append_scan_capture_extents(operand, function, &aliases, validation, &mut ordered)?;
        }
        let group = scan.group.as_ref();
        if let Some(group) = group {
            let mut position = term_end + 1;
            for axis in &group.axes {
                let captures = usize::try_from(axis.captures)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
                let end = position
                    .checked_add(captures)
                    .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
                for operand in call
                    .args
                    .get(position..end)
                    .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?
                {
                    append_scan_capture_extents(
                        operand,
                        function,
                        &aliases,
                        validation,
                        &mut ordered,
                    )?;
                }
                position = end
                    .checked_add(1)
                    .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
            }
        }
    }
    for (_, local, axis) in ordered {
        let tensor_binding = signature
            .resources()
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(local)
            })
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?
            .binding;
        push_axis_extent_resource(signature, tensor_binding, axis, validation)?;
    }
    Ok(())
}

/// Add every axis of a direct tensor helper capture to the enclosing scan's ordered set.
///
/// Operands other than plain places or temporaries, and known nontensor captures, contribute
/// nothing. A tensor must trace to a kernel parameter with known rank: local-only tensors and
/// tensor temporaries cannot supply host-bound shape metadata here. Missing operand types,
/// unresolved tensor roots, unknown ranks, or axes outside `u32` return an extent-operand error.
fn append_scan_capture_extents(
    operand: &MirOperand,
    function: &MirFunction,
    aliases: &ParameterAliases<'_>,
    validation: &MirValidationContext<'_>,
    ordered: &mut std::collections::BTreeSet<(usize, MirLocalId, u32)>,
) -> Result<(), MirAbiError> {
    let (parameter, local, ty) = match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => {
                let root = aliases.resolve(local);
                if let Some((position, parameter)) = function
                    .params
                    .iter()
                    .enumerate()
                    .find(|(_, parameter)| parameter.local == root)
                {
                    (Some(position), Some(root), Some(parameter.ty))
                } else {
                    let ty = function
                        .locals
                        .iter()
                        .find(|decl| decl.id == local)
                        .map(|decl| decl.ty);
                    (None, Some(local), ty)
                }
            }
            MirPlaceBase::Temp(temp) => {
                let ty = function
                    .temps
                    .iter()
                    .find(|candidate| candidate.id == temp)
                    .map(|temp| temp.ty);
                (None, None, ty)
            }
        },
        MirOperand::Temp(temp) => {
            let ty = function
                .temps
                .iter()
                .find(|candidate| candidate.id == *temp)
                .map(|temp| temp.ty);
            (None, None, ty)
        }
        _ => return Ok(()),
    };
    let Some(ty) = ty else {
        return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
    };
    let Type::Tensor(_, shape) = validation.types.get(ty.semantic_id()) else {
        return Ok(());
    };
    let rank = match validation.types.get_index(*shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.len(),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Divide { .. } => 1,
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
            return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
        }
    };
    let (Some(parameter), Some(local)) = (parameter, local) else {
        return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
    };
    for axis in 0..rank {
        ordered.insert((
            parameter,
            local,
            u32::try_from(axis).map_err(|_| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?,
        ));
    }
    Ok(())
}

/// Append dynamic gather axes for an emission signature: table axes first, then ids axes.
///
/// Dimensions and storage bindings must come from the same admitted gather contract.
/// Only `Dim::Runtime` axes receive count-one `u32` resources, in ascending axis order;
/// literal axes need none. With no runtime axes, leave the signature unchanged. This helper
/// neither deduplicates nor validates supplied bindings.
///
/// # Errors
/// Return `MirAbiError` when at least one runtime axis requires a resource and the type table
/// lacks the `u32` extent carrier.
pub(crate) fn append_gather_axis_extent_resources(
    signature: &mut MirKernelSignature,
    table_dims: &[crate::tensor_type::Dim],
    ids_dims: &[crate::tensor_type::Dim],
    table_binding: u32,
    ids_binding: u32,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let runtime_axes = |dims: &[crate::tensor_type::Dim]| {
        dims.iter()
            .enumerate()
            .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
            .map(|(axis, _)| axis as u32)
            .collect::<Vec<u32>>()
    };
    for axis in runtime_axes(table_dims) {
        push_axis_extent_resource(signature, table_binding, axis, validation)?;
    }
    for axis in runtime_axes(ids_dims) {
        push_axis_extent_resource(signature, ids_binding, axis, validation)?;
    }
    Ok(())
}

/// Append one read-only `u32` axis extent after the highest occupied binding.
///
/// The caller supplies an existing tensor binding and zero-based axis; neither is checked
/// here. Missing `u32` is an ABI error, unlike optional runtime-count insertion. This helper
/// does not deduplicate resources and assumes binding arithmetic has remaining capacity.
fn push_axis_extent_resource(
    signature: &mut MirKernelSignature,
    tensor_binding: u32,
    axis: u32,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let extent_ty = validation
        .types
        .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
        .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_U32))?;
    let binding = next_free_binding(signature);
    signature.extra_inputs.push(MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding,
        kind: MirKernelResourceKind::TensorAxisExtent {
            tensor_binding,
            axis,
        },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: MirType::semantic(extent_ty),
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
    });
    Ok(())
}

/// A gather recipe consumes each run-time table axis and, when dynamic, the
/// ids vector's single extent even though neither is read as a MIR
/// `TensorExtent` value in the kernel body.
fn collect_gather_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, u32)>,
) {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement)
                != Some(crate::MirCollectionOp::TensorGather)
            {
                continue;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let [table, ids] = call.args.as_slice() else {
                continue;
            };
            let operand_dims = |arg: &MirOperand| match arg {
                MirOperand::Place(place)
                    if place.projections.is_empty()
                        && matches!(place.base, MirPlaceBase::Local(_)) =>
                {
                    let MirPlaceBase::Local(local) = place.base else {
                        return None;
                    };
                    let ty = crate::local_ty::operand_ty(function, arg)?;
                    let dims = crate::tensor_type::tensor_dims(ty, validation).ok()?;
                    Some((local, dims))
                }
                _ => None,
            };
            let (Some((table_local, table_dims)), Some((ids_local, ids_dims))) =
                (operand_dims(table), operand_dims(ids))
            else {
                continue;
            };
            reads.extend(
                table_dims
                    .iter()
                    .enumerate()
                    .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
                    .map(|(axis, _)| (table_local, axis as u32)),
            );
            if matches!(ids_dims.first(), Some(crate::tensor_type::Dim::Runtime)) {
                reads.push((ids_local, 0));
            }
        }
    }
}

/// The operand axes a run-time-extent matmul consumes: every axis whose dim is
/// `Runtime`, left operand first (M = left axis 0, K = left axis 1), then the
/// right operand (K = right axis 0, N = right axis 1; a rank-1 right operand
/// has only axis 0). Literal axes need no resource.
fn matmul_runtime_axes(
    left: &[crate::tensor_type::Dim],
    right: &[crate::tensor_type::Dim],
) -> (Vec<u32>, Vec<u32>) {
    let runtime = |dims: &[crate::tensor_type::Dim]| {
        dims.iter()
            .enumerate()
            .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
            .map(|(axis, _)| axis as u32)
            .collect::<Vec<u32>>()
    };
    (runtime(left), runtime(right))
}

/// Collect runtime matmul operand axes not expressed as explicit MIR `TensorExtent` values.
///
/// Only two-operand calls with unprojected local operands and resolvable tensor dimensions
/// contribute reads. Other forms are skipped here, not admitted; the matmul contract must
/// separately validate them before emission.
fn collect_matmul_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, u32)>,
) {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement)
                != Some(crate::MirCollectionOp::TensorMatMul)
            {
                continue;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let [left, right] = call.args.as_slice() else {
                continue;
            };
            let operand = |arg: &MirOperand| match arg {
                MirOperand::Place(place)
                    if place.projections.is_empty()
                        && matches!(place.base, MirPlaceBase::Local(_)) =>
                {
                    let MirPlaceBase::Local(local) = place.base else {
                        return None;
                    };
                    let ty = crate::local_ty::operand_ty(function, arg)?;
                    let dims = crate::tensor_type::tensor_dims(ty, validation).ok()?;
                    Some((local, dims))
                }
                _ => None,
            };
            let (Some((left_local, left_dims)), Some((right_local, right_dims))) =
                (operand(left), operand(right))
            else {
                continue;
            };
            let (left_axes, right_axes) = matmul_runtime_axes(&left_dims, &right_dims);
            reads.extend(left_axes.into_iter().map(|axis| (left_local, axis)));
            reads.extend(right_axes.into_iter().map(|axis| (right_local, axis)));
        }
    }
}

/// Append a matmul emission signature's runtime axes, left first and then right.
///
/// The signature must already bind left at zero and right at one. Axes ascend within each
/// operand, and literal dimensions contribute nothing. With no runtime axes, leave the
/// signature unchanged. Binding identity, rank admission, and deduplication remain the
/// caller's responsibility.
///
/// # Errors
/// Return `MirAbiError` when at least one runtime axis needs a binding and the frozen type
/// table lacks a `u32` carrier.
pub(crate) fn append_matmul_runtime_extent_resources(
    signature: &mut MirKernelSignature,
    left_dims: &[crate::tensor_type::Dim],
    right_dims: &[crate::tensor_type::Dim],
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let (left_axes, right_axes) = matmul_runtime_axes(left_dims, right_dims);
    for axis in left_axes {
        push_axis_extent_resource(signature, 0, axis, validation)?;
    }
    for axis in right_axes {
        push_axis_extent_resource(signature, 1, axis, validation)?;
    }
    Ok(())
}

/// Append per-tensor element counts and a final fault record for guarded kernel operations.
///
/// Tensor index forms contribute distinct tensors in analysis order, followed by any new
/// grid-helper tensor captures. Each count names an existing storage-buffer binding.
/// Vector indexes, grouped reduction/scan axes, constant throws, decimal arithmetic, and
/// grid-helper reads also contribute fault slots; only tensor reads need count resources.
/// Fault-site interpretation/order belongs to the corresponding analyses and reflection.
///
/// With no sites, leave the signature unchanged. Otherwise require the frozen `u32` carrier,
/// a resource for every indexed tensor, and a total site count fitting `u32`. The record
/// is stored in `extra_inputs` despite its output role, and must receive the final binding.
fn append_fault_resources(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let forms = super::unproven_indexes(function, validation);
    let vector_forms = super::unproven_vector_indexes(function, validation);
    let throws = super::throw_sites(function, &validation.types).map_or(0, |throws| throws.len());
    let group_axes = grid_reduce_node(function)
        .and_then(|(filum, _)| filum.group.as_ref())
        .map_or(0, |group| group.keys.len())
        + scan_node(function)
            .and_then(|(scan, _)| scan.group.as_ref())
            .map_or(0, |group| group.axes.len());
    let helper_tensors = grid_reduce_helper_tensors(function, validation);
    let d64 = usize::from(super::d64_fault_site(function, validation));
    if forms.is_empty()
        && vector_forms.is_empty()
        && group_axes == 0
        && throws == 0
        && d64 == 0
        && helper_tensors.is_empty()
    {
        return Ok(());
    }
    let word = validation
        .types
        .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
        .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_U32))?;
    let mut tensors: Vec<MirLocalId> = Vec::new();
    for form in &forms {
        if !tensors.contains(&form.tensor) {
            tensors.push(form.tensor);
        }
    }
    for tensor in &helper_tensors {
        if !tensors.contains(tensor) {
            tensors.push(*tensor);
        }
    }
    let mut next_binding = next_free_binding(signature);
    for tensor in tensors {
        let resource = signature
            .resources()
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(tensor)
            })
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?;
        let tensor_binding = resource.binding;
        signature.extra_inputs.push(MirKernelResource {
            group: DEFAULT_KERNEL_RESOURCE_GROUP,
            binding: next_binding,
            kind: MirKernelResourceKind::TensorElementCount { tensor_binding },
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: MirType::semantic(word),
            element_count: 1,
            source_local: None,
            source_name: None,
            reduced_projection: None,
        });
        next_binding += 1;
    }
    let sites = u32::try_from(
        forms.len() + vector_forms.len() + helper_tensors.len() + group_axes + throws + d64,
    )
    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
    signature.extra_inputs.push(MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding: next_binding,
        kind: MirKernelResourceKind::FaultRecord { sites },
        role: MirKernelResourceRole::Output,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty: MirType::semantic(word),
        element_count: u64::from(sites),
        source_local: None,
        source_name: None,
        reduced_projection: None,
    });
    Ok(())
}

/// Build the read-input resources for a kernel's params, in binding order,
/// skipping `vacuum` params (the reverse-AD nil placeholder carries no
/// device storage). Returns the resources and the next free binding.
///
/// `element_type`/`element_count` select the element-shape law per kernel
/// family: the result-tuple arm reads buffer views (`buffer_element_*`), the
/// reduction arm reads device views (`device_view_element_*`).
fn input_resources_for_params(
    inputs: &[MirParam],
    validation: &MirValidationContext<'_>,
    interner: Option<&Interner>,
    allow_host_owned_tensor_entry: bool,
    element_type: impl Fn(MirType, &MirValidationContext<'_>, bool) -> Result<MirType, MirAbiError>,
    element_count: impl Fn(MirType, &MirValidationContext<'_>) -> Result<u64, MirAbiError>,
) -> Result<(Vec<MirKernelResource>, u32), MirAbiError> {
    let mut input_resources = Vec::with_capacity(inputs.len());
    let mut next_binding = 0u32;
    for input in inputs {
        if is_vacuum(input.ty, validation) {
            continue;
        }
        input_resources.push(MirKernelResource {
            group: DEFAULT_KERNEL_RESOURCE_GROUP,
            binding: next_binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: element_type(input.ty, validation, allow_host_owned_tensor_entry)?,
            element_count: element_count(input.ty, validation)?,
            source_local: Some(input.local),
            source_name: param_source_name(input, interner),
            reduced_projection: None,
        });
        next_binding += 1;
    }
    Ok((input_resources, next_binding))
}

/// Construct the primary write output at the selected declared parameter position.
///
/// The caller supplies admitted element type/count metadata. This constructor does not
/// validate the parameter's mode or tensor layout.
fn indexed_view_output_resource(
    output: &MirParam,
    binding: u32,
    element_ty: MirType,
    element_count: u64,
    interner: Option<&Interner>,
) -> MirKernelResource {
    MirKernelResource {
        group: DEFAULT_KERNEL_RESOURCE_GROUP,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Output,
        access: MirKernelResourceAccess::Write,
        element_ty,
        element_count,
        source_local: Some(output.local),
        source_name: param_source_name(output, interner),
        reduced_projection: None,
    }
}

impl MirKernelSignature {
    /// Synthesize an unnamed storage-buffer kernel ABI using the shared default capacity.
    ///
    /// Supply well-formed MIR and its matching type/layout and helper-analysis context. The
    /// constructor selects a supported return-buffer, output-parameter, tuple, or collective
    /// shape and appends required auxiliary resources. It neither validates the full body nor
    /// checks target availability. Use later kernel-plan and target checks before emission.
    ///
    /// No parameter names are resolved, even if `validation` carries an interner: trailing
    /// builtins therefore use positional recognition rather than the named-parameter route.
    /// Tensor entry layouts must be device-handle/device-locus views; host-owned entry tensors
    /// require [`Self::storage_buffer_kernel_with_interner_for_target_entry`].
    ///
    /// # Errors
    /// Return [`MirAbiError`] for unsupported signatures/layouts, incompatible element types
    /// or counts, missing required metadata/carriers, checked size overflows, or more ordinary
    /// storage buffers than `DEFAULT_STORAGE_BUFFER_LIMIT` admits. No partial signature escapes.
    pub fn storage_buffer_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_limit(function, validation, DEFAULT_STORAGE_BUFFER_LIMIT)
    }

    /// Synthesize an unnamed kernel ABI with a caller-selected storage-buffer capacity.
    ///
    /// This has [`Self::storage_buffer_kernel`]'s input and admission contract, except `limit`
    /// replaces the shared default. Only resources of kind `StorageBuffer` count toward that
    /// limit; this is not a check of every target binding or launch limit. No names are resolved,
    /// and host-owned tensor entry layouts remain disallowed.
    ///
    /// # Errors
    /// Return [`MirAbiError`] for the same synthesis failures as [`Self::storage_buffer_kernel`],
    /// including an ordinary storage-buffer count exceeding `limit`.
    pub fn storage_buffer_kernel_with_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, None, false, limit)
    }

    /// Synthesize a named kernel ABI with device-only tensor entries and the default capacity.
    ///
    /// The interner must own the function's parameter symbols. It supplies optional resource
    /// names and recognizes a trailing run of named builtins or `Lane` parameters before the
    /// positional fallback. Nameless parameters keep `source_name == None`.
    /// Other preconditions and guarantees match [`Self::storage_buffer_kernel`].
    ///
    /// # Errors
    /// Return [`MirAbiError`] for unsupported signatures/layouts, incompatible types/counts,
    /// invalid or duplicate builtin inputs, missing required metadata, checked size overflows,
    /// or ordinary storage buffers beyond the shared default limit.
    pub fn storage_buffer_kernel_with_interner(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_interner_and_limit(
            function,
            validation,
            interner,
            DEFAULT_STORAGE_BUFFER_LIMIT,
        )
    }

    /// Synthesize a named, device-only tensor-entry ABI with a caller-selected capacity.
    ///
    /// The interner and validation tables must belong to the supplied MIR. Name-based builtin
    /// classification follows [`Self::storage_buffer_kernel_with_interner`]; capacity counting
    /// follows [`Self::storage_buffer_kernel_with_limit`]. Input MIR and arenas are not mutated.
    ///
    /// # Errors
    /// Return [`MirAbiError`] for signature/type/layout/builtin failures, missing required
    /// metadata, checked size overflows, or an ordinary storage-buffer count exceeding `limit`.
    pub fn storage_buffer_kernel_with_interner_and_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, Some(interner), false, limit)
    }

    /// Synthesize a named target-entry ABI, also admitting host-owned host-locus tensor views.
    ///
    /// This relaxes only tensor storage/locus admission relative to
    /// [`Self::storage_buffer_kernel_with_interner`]. Views must still meet the shared element,
    /// rank, row-major, contiguous, and zero-offset rules. It does not upload buffers, change
    /// tensor ownership, or prove a target execution route. The caller supplies the symbol owner
    /// and coherent validation metadata; the shared default storage-buffer capacity applies.
    ///
    /// # Errors
    /// Return [`MirAbiError`] for unsupported signatures/layouts, incompatible types/counts,
    /// builtin failures, missing required metadata, checked size overflows, or ordinary storage
    /// buffers beyond the default limit. No partially synthesized signature is returned.
    pub fn storage_buffer_kernel_with_interner_for_target_entry(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_interner_for_target_entry_and_limit(
            function,
            validation,
            interner,
            DEFAULT_STORAGE_BUFFER_LIMIT,
        )
    }

    /// Synthesize a named target-entry ABI with host-owned view admission and an explicit limit.
    ///
    /// Input coherence and view restrictions match
    /// [`Self::storage_buffer_kernel_with_interner_for_target_entry`]. The supplied `limit`
    /// replaces only the ordinary `StorageBuffer` count check; auxiliary resource kinds do not
    /// count toward it. Target-specific emission and execution checks still follow synthesis.
    ///
    /// # Errors
    /// Return [`MirAbiError`] for signature/type/layout/builtin failures, missing required
    /// metadata, checked size overflows, or an ordinary storage-buffer count exceeding `limit`.
    pub fn storage_buffer_kernel_with_interner_for_target_entry_and_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, Some(interner), true, limit)
    }

    /// Select the signature family, append shared auxiliary resources, and enforce buffer capacity.
    ///
    /// Specialized tuple/collective forms precede generic return and indexed-view matching.
    /// `interner == None` disables name-based classification, not merely name presentation.
    /// Builders own their provisional signatures, so any append failure discards the partial
    /// result. Only the final ordinary storage-buffer count is compared with `limit`.
    fn storage_buffer_kernel_with_names(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        // Reject matrices before arity matching so unsupported matrix I/O receives its
        // specific diagnostic rather than a misleading parameter-count error.
        reject_kernel_matrix_abi(function, validation)?;

        // Tuple elements need separate output bindings. Select that family before a
        // single-output builder mistakes the tuple for an unsupported aggregate element.
        let signature =
            if !function.params.is_empty() && result_tuple_count(function, validation).is_some() {
                Self::multi_output_return_kernel(
                    function,
                    &function.params,
                    validation,
                    interner,
                    allow_host_owned_tensor_entry,
                )?
            } else if let Some(signature) = Self::scan_return_kernel(
                function,
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )? {
                signature
            } else if let Some(signature) = Self::grouped_grid_reduce_return_kernel(
                function,
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )? {
                signature
            } else if let Some(interner) = interner {
                if let Some(signature) = Self::source_named_indexed_view_kernel(
                    function,
                    validation,
                    interner,
                    allow_host_owned_tensor_entry,
                )? {
                    signature
                } else {
                    Self::fallback_kernel_signature(
                        function,
                        validation,
                        Some(interner),
                        allow_host_owned_tensor_entry,
                    )?
                }
            } else {
                Self::fallback_kernel_signature(
                    function,
                    validation,
                    interner,
                    allow_host_owned_tensor_entry,
                )?
            };
        let mut signature = signature;
        // Stage scratch precedes axis metadata, then counts and the final fault binding.
        // Every consumer must preserve this shared positional ABI across collective stages.
        append_scan_scratch_resources(function, &mut signature, validation)?;
        append_partials_scratch_resource(function, &mut signature, validation)?;
        append_tensor_extent_resources(function, &mut signature, validation)?;
        append_fault_resources(function, &mut signature, validation)?;
        // Exceeding the selected ordinary-buffer capacity rules out this whole-function
        // signature. Device-program assembly can then try decomposition instead of
        // emitting a kernel known to exceed that capacity.
        let buffer_count = signature
            .resources()
            .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
            .count();
        if !limit.admits(buffer_count) {
            return Err(storage_buffer_limit_error(buffer_count, limit));
        }
        Ok(signature)
    }

    /// Build a source-shaped scan return ABI, or return `Ok(None)` when no scan is recognized.
    ///
    /// The source must resolve to a read-only tensor parameter and have the same semantic
    /// shape and flat count as the return; a known source rank must equal the node's rank.
    /// The return element may differ, as for count/all/any, which is why this precedes generic
    /// same-element matching. Captures are read-only scalar, tensor, or genus resources;
    /// `Lane` parameters become builtins and `vacuum` parameters consume no binding.
    ///
    /// Empty and runtime-shaped counts remain on resources, while dispatch uses one as a
    /// placeholder. Staged scratch and axis metadata are appended by the outer constructor.
    /// Recognized scans with invalid shapes, capture modes, layouts, or counts return errors
    /// rather than falling back to another family.
    fn scan_return_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        let Some((scan, source_local)) = scan_node(function) else {
            return Ok(None);
        };
        let Some(source_param) = function
            .params
            .iter()
            .find(|param| param.local == source_local)
        else {
            return Err(MirAbiError::new(
                "scan source does not resolve to a kernel input",
            ));
        };
        if source_param.mode == MirParamMode::MutRef {
            return Err(MirAbiError::new(
                "scan source must be a read-only kernel input",
            ));
        }
        let source_shape = scan_tensor_shape(source_param.ty, validation)
            .ok_or_else(|| MirAbiError::new("scan source must be a tensor kernel input"))?;
        let result_shape = scan_tensor_shape(function.return_ty, validation)
            .ok_or_else(|| MirAbiError::new("scan return must be a source-shaped tensor"))?;
        if !validation.types.index_equals(source_shape, result_shape) {
            return Err(MirAbiError::new(
                "scan return shape differs from its source",
            ));
        }
        if let Some(rank) = scan_tensor_rank(source_shape, &validation.types)
            && rank != usize::from(scan.rank)
        {
            return Err(MirAbiError::new("scan rank differs from its source tensor"));
        }
        let source_element_count = scan_tensor_element_count(source_param.ty, validation)?;
        let return_element_count = scan_tensor_element_count(function.return_ty, validation)?;
        if source_element_count != return_element_count {
            return Err(MirAbiError::new(
                "scan return element count differs from its source",
            ));
        }
        let return_element_ty = buffer_element_type(
            function.return_ty,
            validation,
            allow_host_owned_tensor_entry,
        )?;
        let mut resources = Vec::new();
        for param in function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
        {
            if param.mode == MirParamMode::MutRef {
                return Err(MirAbiError::new(
                    "scan kernels require read-only capture parameters",
                ));
            }
            if is_vacuum(param.ty, validation) {
                continue;
            }
            if let Some(genus) = genus_param_layout(param.ty, validation)? {
                resources.push(MirKernelResource {
                    group: DEFAULT_KERNEL_RESOURCE_GROUP,
                    binding: u32::try_from(resources.len())
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    kind: MirKernelResourceKind::GenusParam {
                        size_bytes: genus.size,
                    },
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty: param.ty,
                    element_count: 1,
                    source_local: Some(param.local),
                    source_name: param_source_name(param, interner),
                    reduced_projection: None,
                });
                continue;
            }
            let element_ty =
                buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?;
            let element_count = if param.local == source_local {
                source_element_count
            } else if Self::is_kernel_scalar_input(param.ty, validation)? {
                buffer_element_count(param.ty, validation)?
            } else {
                device_view_element_count_or_runtime(param.ty, validation)?
            };
            resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(resources.len())
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty,
                element_count,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
            });
        }
        let input = resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let output_binding = u32::try_from(resources.len())
            .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
        let extra_inputs = resources.into_iter().skip(1).collect();
        let builtin_inputs = function
            .params
            .iter()
            .filter(|param| param.mode == MirParamMode::Lane)
            .map(|param| MirKernelBuiltinInput {
                local: param.local,
                source_name: param_source_name(param, interner),
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: param.ty,
            })
            .collect();
        let mut called_builtins = vec![MirKernelBuiltin::GlobalInvocationX];
        called_builtins.extend(called_builtins_for_function(function));
        Ok(Some(Self {
            function: function.id,
            input,
            extra_inputs,
            output: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: output_binding,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: return_element_ty,
                element_count: return_element_count,
                source_local: None,
                source_name: None,
                reduced_projection: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs,
            called_builtins,
            workgroup: MirWorkgroupSize {
                x: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
                y: 1,
                z: 1,
            },
            dispatch_size: MirKernelDispatchSize {
                x: if source_element_count == 0
                    || source_element_count == RUNTIME_SHAPED_ELEMENT_COUNT
                {
                    1
                } else {
                    source_element_count
                },
                y: 1,
                z: 1,
            },
        }))
    }

    /// Build a grouped grid-reduction tensor return ABI when the node and return select it.
    ///
    /// `Ok(None)` means no grid reduction, no grouping, or no direct tensor return. Otherwise
    /// the literal returned dimensions must match the node's bucket dimensions. Read-only
    /// non-lane parameters become input buffers; lane parameters become builtins. The fresh
    /// output counts buckets independently of source length, so generic equal-count admission
    /// would be incorrect. Shape, mode, layout, and count errors propagate as ABI failures.
    fn grouped_grid_reduce_return_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        let Some((filum, _)) = grid_reduce_node(function) else {
            return Ok(None);
        };
        let Some(group) = filum.group.as_ref() else {
            return Ok(None);
        };
        let Type::Tensor(_, result_shape) = validation.types.get(function.return_ty.semantic_id())
        else {
            return Ok(None);
        };
        let returned = radix_types::i64s_from_literal_index(*result_shape, &validation.types)
            .and_then(|shape| {
                shape
                    .into_iter()
                    .map(u64::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .ok()
            });
        if returned.as_deref() != Some(group.dimensions.as_slice()) {
            return Err(MirAbiError::new(
                "grouped grid reduction return shape differs from its literal bucket shape",
            ));
        }
        let builtin_inputs = function
            .params
            .iter()
            .filter(|param| param.mode == MirParamMode::Lane)
            .map(|param| MirKernelBuiltinInput {
                local: param.local,
                source_name: param_source_name(param, interner),
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: param.ty,
            })
            .collect();
        let params: Vec<_> = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect();
        if params.is_empty()
            || params
                .iter()
                .any(|param| param.mode == MirParamMode::MutRef)
        {
            return Err(MirAbiError::new(
                "grouped grid reduction return requires read-only input parameters",
            ));
        }
        let return_element_ty = buffer_element_type(
            function.return_ty,
            validation,
            allow_host_owned_tensor_entry,
        )?;
        let return_element_count = buffer_element_count(function.return_ty, validation)?;
        let mut inputs = Vec::with_capacity(params.len());
        for (binding, param) in params.iter().enumerate() {
            let element_ty =
                buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?;
            let element_count = buffer_element_count(param.ty, validation)?;
            inputs.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(binding)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty,
                element_count,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
            });
        }
        let input = inputs
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs = inputs.into_iter().skip(1).collect();
        let output_binding = u32::try_from(params.len())
            .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
        Ok(Some(Self {
            function: function.id,
            input,
            extra_inputs,
            output: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: output_binding,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: return_element_ty,
                element_count: return_element_count,
                source_local: None,
                source_name: None,
                reduced_projection: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs,
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize {
                x: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
                y: 1,
                z: 1,
            },
            dispatch_size: MirKernelDispatchSize {
                x: return_element_count,
                y: 1,
                z: 1,
            },
        }))
    }

    /// The single-input / multi-input / indexed-view kernel shape dispatch —
    /// the non-tuple, non-named-param arms of the storage-buffer synthesis.
    fn fallback_kernel_signature(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        // A scalar-return reduction writes per-workgroup partials, not an elementwise
        // scalar buffer. Recognize it before generic return matching rejects that shape.
        if let Some(signature) = Self::reduction_scalar_return_kernel(
            function,
            validation,
            interner,
            allow_host_owned_tensor_entry,
        )? {
            return Ok(signature);
        }

        if Self::is_single_lane_form(function, validation)
            || Self::is_elementwise_output_form(function, validation)
        {
            let output_position = function
                .params
                .iter()
                .position(|param| param.mode == MirParamMode::MutRef)
                .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
            return Self::single_lane_kernel(
                function,
                output_position,
                IndexedViewKernelContext {
                    validation,
                    builtin_inputs: Vec::new(),
                    interner,
                    allow_host_owned_tensor_entry,
                    output_position: u32::try_from(output_position)
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    extra_output_positions: Vec::new(),
                },
            );
        }

        match function.params.as_slice() {
            [param] => Self::return_buffer_kernel(
                function,
                validation,
                param,
                interner,
                allow_host_owned_tensor_entry,
            ),
            inputs if !inputs.is_empty() && !is_vacuum(function.return_ty, validation) => {
                Self::multi_input_return_buffer_kernel(
                    function,
                    validation,
                    inputs,
                    interner,
                    allow_host_owned_tensor_entry,
                )
            }
            [inputs @ .., output, index] if !inputs.is_empty() => {
                let context = IndexedViewKernelContext {
                    validation,
                    builtin_inputs: vec![builtin_input_for_index_param(index, interner)],
                    interner,
                    allow_host_owned_tensor_entry,
                    output_position: u32::try_from(inputs.len())
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    extra_output_positions: Vec::new(),
                };
                if let [input] = inputs {
                    Self::indexed_view_kernel(function, input, output, index, context)
                } else {
                    Self::multi_input_indexed_view_kernel(
                        function,
                        inputs,
                        output,
                        &[],
                        Some(index),
                        context,
                    )
                }
            }
            _ => Err(MirAbiError::new(
                "kernel must have either one buffer parameter or input*/output/index parameters",
            )),
        }
    }

    /// Recognize an indexed-view signature with a trailing run of builtin parameters.
    ///
    /// `Ok(None)` means too few parameters or no recognized trailing run, allowing positional
    /// fallback. A recognized run must follow at least two resource parameters. Its builtins
    /// must be unique `u32` inputs. The first `mut` parameter is the primary output; additional
    /// `mut` outputs are allowed only in lane form. Without `mut`, the last declared resource
    /// retains the positional output role. Output bindings preserve declaration positions.
    ///
    /// A lone tensor input can take the specialized builder; scalar/genus inputs and multiple
    /// outputs use the general builder. Invalid recognized forms return errors, not `None`.
    fn source_named_indexed_view_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        let params = function.params.as_slice();
        if params.len() < 3 {
            return Ok(None);
        }

        let mut builtin_start = params.len();
        while builtin_start > 0
            && (params[builtin_start - 1].mode == MirParamMode::Lane
                || named_builtin_for_param(&params[builtin_start - 1], interner).is_some())
        {
            builtin_start -= 1;
        }
        if builtin_start == params.len() {
            return Ok(None);
        }
        if builtin_start < 2 {
            return Err(MirAbiError::new(
                "indexed view kernel requires input/output parameters before builtin parameters",
            ));
        }

        // The output is the `mut` tensor parameter, wherever it sits among
        // the non-lane parameters; a kernel with no `mut` parameter keeps the
        // legacy positional rule (the last one). Scalars and input tensors may
        // appear before or after it, in any number and interleaving.
        let declared = &params[..builtin_start];
        let mut_positions: Vec<usize> = declared
            .iter()
            .enumerate()
            .filter(|(_, param)| param.mode == MirParamMode::MutRef)
            .map(|(position, _)| position)
            .collect();
        // A lane-form kernel may declare several `mut` outputs: the first is
        // the output and the rest are `extra_outputs`, each written at its own
        // lane coordinates. Any other shape keeps the one-output rule.
        let (output_position, extra_positions): (usize, Vec<usize>) = match mut_positions.as_slice()
        {
            [] => (declared.len() - 1, Vec::new()),
            [position] => (*position, Vec::new()),
            [first, rest @ ..] if is_lane_form(function) => (*first, rest.to_vec()),
            _ => {
                return Err(MirAbiError::new(
                    "indexed view kernel declares more than one `mut` output parameter",
                ));
            }
        };
        let output = &declared[output_position];
        let inputs: Vec<MirParam> = declared
            .iter()
            .enumerate()
            .filter(|(position, _)| {
                *position != output_position && !extra_positions.contains(position)
            })
            .map(|(_, param)| param.clone())
            .collect();
        let extra_outputs: Vec<(u32, MirParam)> = extra_positions
            .iter()
            .map(|position| {
                Ok((
                    u32::try_from(*position)
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    declared[*position].clone(),
                ))
            })
            .collect::<Result<_, MirAbiError>>()?;
        let builtin_params = &params[builtin_start..];
        let builtin_inputs = builtin_inputs_for_named_params(builtin_params, validation, interner)?;
        let context = IndexedViewKernelContext {
            validation,
            builtin_inputs,
            interner: Some(interner),
            allow_host_owned_tensor_entry,
            output_position: u32::try_from(output_position)
                .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
            extra_output_positions: extra_outputs
                .iter()
                .map(|(position, _)| *position)
                .collect(),
        };
        // The single positional-input arm reads its input as a tensor device
        // view: a lone scalar input (`seed(mut w, i32 salt)`) is a count-one
        // resource and takes the multi-input arm like every scalar beside
        // tensors.
        let single_tensor_input = match inputs.as_slice() {
            [input]
                if extra_outputs.is_empty()
                    && genus_param_layout(input.ty, validation)?.is_none()
                    && !Self::is_kernel_scalar_input(input.ty, validation)? =>
            {
                Some(input)
            }
            _ => None,
        };
        if let Some(input) = single_tensor_input {
            Self::indexed_view_kernel(function, input, output, &builtin_params[0], context)
                .map(Some)
        } else {
            Self::multi_input_indexed_view_kernel(
                function,
                &inputs,
                output,
                &extra_outputs,
                Some(&builtin_params[0]),
                context,
            )
            .map(Some)
        }
    }

    /// Split a nonempty tuple return into independent device-view output resources.
    ///
    /// Non-`vacuum` parameters become read inputs in declaration order. Outputs follow them
    /// in tuple order, with separate element types and counts; dispatch covers the maximum
    /// output count so no larger output is left incomplete. Consumers must guard each output
    /// by its own extent. Empty tuples and an empty resource-bearing input set are errors.
    ///
    /// When the simple tuple-construction pattern can be recovered, preserve its field-local
    /// origins so device-program assembly can join producer and consumer buffers. Failure to
    /// recover origins leaves them absent without rejecting an otherwise supported ABI.
    fn multi_output_return_kernel(
        function: &MirFunction,
        inputs: &[MirParam],
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        let Type::Tuple(elements) = validation.types.get(function.return_ty.semantic_id()) else {
            return Err(MirAbiError::new(ERR_KERNEL_RESULT_TUPLE_REQUIRED));
        };
        if elements.is_empty() {
            return Err(MirAbiError::new(ERR_KERNEL_RESULT_TUPLE_REQUIRED));
        }

        // A vacuum residual carries no device storage. Allocate outputs after the
        // remaining inputs so omitting it cannot leave overlapping resource bindings.
        let (input_resources, next_binding) = input_resources_for_params(
            inputs,
            validation,
            interner,
            allow_host_owned_tensor_entry,
            buffer_element_type,
            buffer_element_count,
        )?;
        let input = input_resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT))?;
        let extra_inputs = input_resources.into_iter().skip(1).collect();

        // Decomposed subchains share the source local table. Preserving field origins
        // lets buffer unification connect producer and consumer slots for the same local
        // rather than inventing a separate, uninitialized input buffer.
        let return_fields = Self::return_tuple_field_locals(function);
        let mut outputs = Vec::with_capacity(elements.len());
        for (index, element) in elements.iter().enumerate() {
            let element_ty = MirType::semantic(*element);
            let view_ty =
                device_view_element_type(element_ty, validation, allow_host_owned_tensor_entry)?;
            let view_count = device_view_element_count(element_ty, validation)?;
            outputs.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: next_binding
                    .checked_add(u32::try_from(index).unwrap_or(u32::MAX))
                    .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: view_ty,
                element_count: view_count,
                source_local: return_fields
                    .as_ref()
                    .and_then(|fields| fields.get(index).copied()),
                source_name: None,
                reduced_projection: None,
            });
        }
        let output = outputs.remove(0);
        let extra_outputs = outputs;
        // The first output need not be the largest. Dispatch their union and leave
        // per-output bounds guards to the kernel plan, avoiding incomplete larger outputs.
        let dispatch_count = extra_outputs
            .iter()
            .fold(output.element_count, |union, extra| {
                union.max(extra.element_count)
            });

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output,
            extra_outputs,
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(dispatch_count),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        Ok(signature)
    }

    /// Recover tuple-field local bases from a single-block return and matching construction.
    ///
    /// A returned local place or temporary is matched to a tuple `Construct` by destination
    /// base. Ordered, non-spread fields must each be local-place operands; their base local
    /// IDs are returned in field order. Projections are not checked here. This is origin
    /// recovery for buffer joining, not proof of tuple contents across arbitrary writes.
    /// `None` means the supported construction pattern or all field origins could not be found.
    fn return_tuple_field_locals(function: &MirFunction) -> Option<Vec<MirLocalId>> {
        if function.blocks.len() != 1 {
            return None;
        }
        let block = &function.blocks[0];
        let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
            return None;
        };
        let base = match operand {
            MirOperand::Place(place) => place.base.clone(),
            MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
            _ => return None,
        };
        let destination_matches = |place: &MirPlace| place.base == base;
        block.statements.iter().find_map(|statement| {
            let MirStatementKind::Construct {
                destination,
                aggregate,
            } = &statement.kind
            else {
                return None;
            };
            if !destination_matches(destination) {
                return None;
            }
            if aggregate.kind != MirAggregateKind::Tuple {
                return None;
            }
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return None;
            };
            items
                .iter()
                .map(|item| match item {
                    MirAggregateItem::Operand(MirOperand::Place(place)) => {
                        crate::read_analysis::place_local_base(place)
                    }
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
        })
    }

    /// Build the host-combined partials ABI for a non-lane scalar-return reduction.
    ///
    /// `Ok(None)` means lane form, no reduction contract, or a nonscalar return layout.
    /// Every non-`vacuum` parameter must be an admitted device view. The output element is
    /// taken from the primary input and its count from the contract's workgroup partials;
    /// workgroup width and dispatch length also come from that contract. The eventual scalar
    /// result is combined outside this signature. Contract and resource-admission errors
    /// propagate rather than selecting a different family.
    fn reduction_scalar_return_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        // The lane form never takes the host-combined partials ABI: a grid
        // reduction combines through the dispatcher-owned scratch instead.
        if is_lane_form(function) {
            return Ok(None);
        }
        let Some(contract) = collection_op_contract(function, validation)? else {
            return Ok(None);
        };
        let CollectionOpContract::Reduction {
            length,
            workgroup_x,
            partials,
        } = contract
        else {
            return Ok(None);
        };
        // The return must be a scalar (the reduction result) — tensor and
        // tuple returns have their own signature arms.
        if !matches!(
            validation.layouts.layout_for_type(function.return_ty),
            Ok(layout) if matches!(layout.kind, MirLayoutKind::Scalar(_))
        ) {
            return Ok(None);
        }

        let (input_resources, next_binding) = input_resources_for_params(
            &function.params,
            validation,
            interner,
            allow_host_owned_tensor_entry,
            device_view_element_type,
            device_view_element_count,
        )?;
        let input = input_resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs = input_resources.into_iter().skip(1).collect();
        let reduction_element_ty = input.element_ty;

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: next_binding,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: reduction_element_ty,
                element_count: partials,
                source_local: None,
                source_name: None,
                reduced_projection: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            // The grid-stride loop must start from a global index, even when the body
            // has no explicit builtin call. Emitters add local/workgroup dependencies
            // for the reduction tree and partial write separately.
            called_builtins: {
                let mut builtins = vec![MirKernelBuiltin::GlobalInvocationX];
                builtins.extend(called_builtins_for_function(function));
                builtins
            },
            workgroup: MirWorkgroupSize {
                x: workgroup_x,
                y: 1,
                z: 1,
            },
            dispatch_size: MirKernelDispatchSize {
                x: length,
                y: 1,
                z: 1,
            },
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        Ok(Some(signature))
    }

    /// Build one input and one returned output, with ordinary buffers sharing an element shape.
    ///
    /// Without a collection operation, a nonvector input must equal the return's semantic type.
    /// Nonvector element types and flat counts must match even when the semantic type check
    /// is bypassed. A by-value vector is instead one packed input value, exempt from both
    /// elementwise checks. Output admission and collection launch-contract checks still apply.
    fn return_buffer_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        param: &MirParam,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        let vector = vector_param_layout(param.ty, validation)?;
        // A by-value vector is a count-one input resource, not an elementwise
        // buffer. As in the multi-input arm, its lanes are read together and
        // the returned scalar or tensor owns the output extent independently.
        if vector.is_none()
            && !kernel_has_collection_op(function, |_| true)
            && !validation
                .types
                .equals(param.ty.semantic_id(), function.return_ty.semantic_id())
        {
            return Err(MirAbiError::new(ERR_KERNEL_PARAM_RETURN_MISMATCH));
        }

        let (param_element_ty, param_element_count) = if vector.is_some() {
            (param.ty, 1)
        } else {
            (
                buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?,
                buffer_element_count(param.ty, validation)?,
            )
        };
        let return_element_ty = buffer_element_type(
            function.return_ty,
            validation,
            allow_host_owned_tensor_entry,
        )?;
        let return_element_count = buffer_element_count(function.return_ty, validation)?;
        if vector.is_none() {
            require_same_element_type(param_element_ty, return_element_ty, validation)?;
            // The return-buffer equality law (shared with the multi-input arm):
            // the input and output buffers are flat views of the same element
            // count, so a host can assume one elementwise shape across bindings.
            // A rectangular transpose's `[M,N]` and `[N,M]` shapes both hold the
            // flat `M·N` count, so it passes here; genuinely size-changing
            // kernels fail closed with the elementwise-only diagnostic.
            if param_element_count != return_element_count {
                return Err(MirAbiError::new(ERR_KERNEL_IO_ELEMENT_MISMATCH));
            }
        }

        let mut signature = Self {
            function: function.id,
            input: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: param_element_ty,
                element_count: param_element_count,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
            },
            extra_inputs: Vec::new(),
            output: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: 1,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: return_element_ty,
                element_count: return_element_count,
                source_local: None,
                source_name: None,
                reduced_projection: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(return_element_count),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        // Equal flat counts do not imply generic 1D launch geometry: a rectangular
        // transpose still needs its tiled workgroup and dispatch contract.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Build read resources for multiple parameters and a fresh returned output buffer.
    ///
    /// Tensor inputs share the return's element type and flat count. Device-safe scalar inputs
    /// and packed by-value vectors are count-one broadcast values, exempt from those equality
    /// checks. Bindings follow input declaration order, then the output; an empty input set is
    /// refused. A resolved collection operation may replace the generic launch/output contract.
    fn multi_input_return_buffer_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        inputs: &[MirParam],
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        let return_element_ty = buffer_element_type(
            function.return_ty,
            validation,
            allow_host_owned_tensor_entry,
        )?;
        let return_element_count = buffer_element_count(function.return_ty, validation)?;

        let mut input_resources = Vec::with_capacity(inputs.len());
        for (binding, input) in inputs.iter().enumerate() {
            let vector = vector_param_layout(input.ty, validation)?;
            let (input_element_ty, input_element_count) = if vector.is_some() {
                // A by-value vector parameter (`vf32[4]`) is a count-one
                // input resource whose element is the vector itself: the
                // reflection resolves its lane scalar and packed byte width,
                // and the emitters declare it as one constant/uniform value
                // (`float4` on Metal). It does not participate in the tensor
                // elementwise equality law — its value is supplied once and
                // read lane-wise by the kernel body, like a scalar.
                (input.ty, 1)
            } else {
                (
                    buffer_element_type(input.ty, validation, allow_host_owned_tensor_entry)?,
                    buffer_element_count(input.ty, validation)?,
                )
            };
            // A device-safe scalar is a count-one input resource. It does
            // not participate in the tensor elementwise equality law: its
            // value is supplied once and broadcast by the kernel body.
            if vector.is_none() && !Self::is_kernel_scalar_input(input.ty, validation)? {
                require_same_element_type(input_element_ty, return_element_ty, validation)?;
                if input_element_count != return_element_count {
                    return Err(MirAbiError::new(ERR_KERNEL_IO_ELEMENT_MISMATCH));
                }
            }
            input_resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(binding)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: input_element_ty,
                element_count: input_element_count,
                source_local: Some(input.local),
                source_name: param_source_name(input, interner),
                reduced_projection: None,
            });
        }

        let input = input_resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs = input_resources.into_iter().skip(1).collect();

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(inputs.len())
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: return_element_ty,
                element_count: return_element_count,
                source_local: None,
                source_name: None,
                reduced_projection: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(return_element_count),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        // Operation launch geometry must not depend on how many inputs selected this arm.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// True when `ty` is a device-safe scalar represented as a count-one
    /// storage resource rather than a tensor device view.
    ///
    /// Layout lookup failures return an ABI error; a known layout outside the admitted scalar
    /// set returns `false`, allowing the caller to try a tensor or structured-value rule.
    fn is_kernel_scalar_input(
        ty: MirType,
        validation: &MirValidationContext<'_>,
    ) -> Result<bool, MirAbiError> {
        let layout = validation
            .layouts
            .layout_for_type(ty)
            .map_err(|error| MirAbiError::new(error.message))?;
        Ok(matches!(
            layout.kind,
            MirLayoutKind::Scalar(scalar) if crate::tensor_type::is_kernel_element_layout(scalar)
        ))
    }

    /// Build a one-input output-parameter ABI with an explicit `u32` invocation index.
    ///
    /// The function must return `vacuum`; input and output must be admitted device views.
    /// Non-lane forms require compatible element types (including the BF16-left matmul
    /// exception), but their counts need not match. Runtime counts retain their resource
    /// sentinel and seed a one-invocation dispatch until launch planning resolves real extents.
    /// Declared output position determines input binding; collection launch rules apply last.
    fn indexed_view_kernel(
        function: &MirFunction,
        input: &MirParam,
        output: &MirParam,
        index: &MirParam,
        context: IndexedViewKernelContext<'_>,
    ) -> Result<Self, MirAbiError> {
        let validation = context.validation;
        if !is_vacuum(function.return_ty, validation) {
            return Err(MirAbiError::new(ERR_INDEXED_VIEW_RETURNS_VACUUM));
        }
        require_u32_index(index.ty, validation)?;

        let input_element_ty =
            device_view_element_type(input.ty, validation, context.allow_host_owned_tensor_entry)?;
        let output_element_ty =
            device_view_element_type(output.ty, validation, context.allow_host_owned_tensor_entry)?;
        if !is_lane_form(function) {
            require_indexed_element_compatibility(
                function,
                input_element_ty,
                output_element_ty,
                validation,
                true,
            )?;
        }
        let input_element_count = device_view_element_count_or_runtime(input.ty, validation)?;
        let output_element_count = device_view_element_count_or_runtime(output.ty, validation)?;

        let mut signature = Self {
            function: function.id,
            input: MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: input_binding(0, context.output_position, &[])?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: input_element_ty,
                element_count: input_element_count,
                source_local: Some(input.local),
                source_name: param_source_name(input, context.interner),
                reduced_projection: None,
            },
            extra_inputs: Vec::new(),
            output: indexed_view_output_resource(
                output,
                context.output_position,
                output_element_ty,
                output_element_count,
                context.interner,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: context.builtin_inputs,
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(
                if output_element_count == super::RUNTIME_SHAPED_ELEMENT_COUNT {
                    1
                } else {
                    output_element_count
                },
            ),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        // Reduction and matmul output size alone cannot describe their launch geometry.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Build an output-parameter ABI with scalar/genus/tensor inputs and optional extra outputs.
    ///
    /// The return must be `vacuum`, and an explicit index, when present, must be `u32`.
    /// `index == None` distinguishes a sequential single-invocation body from an elementwise
    /// output body using `body_has_tensor_elementwise`. Lane and sequential bodies can index
    /// heterogeneous tensors; other forms enforce indexed element compatibility. The caller
    /// provides already selected extra-output positions and classified builtins in `context`.
    ///
    /// A dispatch candidate covers the largest known output, using one for unresolved counts.
    /// A sequential body overrides it to one and skips collection launch rules; all other
    /// forms apply the resolved collection contract. Admission/count failures return ABI errors.
    fn multi_input_indexed_view_kernel(
        function: &MirFunction,
        inputs: &[MirParam],
        output: &MirParam,
        extra_outputs: &[(u32, MirParam)],
        index: Option<&MirParam>,
        context: IndexedViewKernelContext<'_>,
    ) -> Result<Self, MirAbiError> {
        let validation = context.validation;
        if !is_vacuum(function.return_ty, validation) {
            return Err(MirAbiError::new(ERR_INDEXED_VIEW_RETURNS_VACUUM));
        }
        // No index parameter: a single-lane kernel, whose tensors are read and
        // written at the body's own indices exactly like a lane-form kernel's.
        if let Some(index) = index {
            require_u32_index(index.ty, validation)?;
        }
        // An elementwise output-parameter kernel has no index parameter either,
        // but it is not a single lane: it runs per element.
        let elementwise_output = index.is_none() && body_has_tensor_elementwise(function);
        let per_lane = (index.is_none() && !elementwise_output) || is_lane_form(function);

        let output_element_ty =
            device_view_element_type(output.ty, validation, context.allow_host_owned_tensor_entry)?;
        let output_element_count = device_view_element_count_or_runtime(output.ty, validation)?;
        let input_resources = Self::multi_input_resources(
            inputs,
            function,
            validation,
            per_lane,
            output_element_ty,
            &context,
        )?;

        let input = input_resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs = input_resources.into_iter().skip(1).collect();

        // Further `mut` outputs of a lane-form kernel, each bound at its
        // declared position. The dispatch covers the largest output, so no
        // output's per-output domain is under-filled.
        let mut extra_output_resources = Vec::with_capacity(extra_outputs.len());
        let mut dispatch_count = output_element_count;
        for (position, extra) in extra_outputs {
            let element_ty = device_view_element_type(
                extra.ty,
                validation,
                context.allow_host_owned_tensor_entry,
            )?;
            let element_count = device_view_element_count_or_runtime(extra.ty, validation)?;
            if dispatch_count == super::RUNTIME_SHAPED_ELEMENT_COUNT
                || (element_count != super::RUNTIME_SHAPED_ELEMENT_COUNT
                    && element_count > dispatch_count)
            {
                dispatch_count = element_count;
            }
            extra_output_resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: *position,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty,
                element_count,
                source_local: Some(extra.local),
                source_name: param_source_name(extra, context.interner),
                reduced_projection: None,
            });
        }

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output: indexed_view_output_resource(
                output,
                context.output_position,
                output_element_ty,
                output_element_count,
                context.interner,
            ),
            extra_outputs: extra_output_resources,
            accumulation_buffers: Vec::new(),
            builtin_inputs: context.builtin_inputs,
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(
                if dispatch_count == super::RUNTIME_SHAPED_ELEMENT_COUNT {
                    1
                } else {
                    dispatch_count
                },
            ),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        if index.is_none() && !elementwise_output {
            // Single lane: one thread runs the whole body. No recipe contract
            // applies; the body's collection-op statements are scalar math.
            signature.dispatch_size = MirKernelDispatchSize { x: 1, y: 1, z: 1 };
            return Ok(signature);
        }
        // Reduction and matmul output size alone cannot describe their launch geometry.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Classify indexed-view inputs without losing their declared binding positions.
    ///
    /// Genus and scalar inputs are count-one values; tensors use static or runtime flat counts.
    /// Unless `per_lane`, tensor elements must match the output, with exceptions for a gather
    /// ids parameter and the first BF16 input of a dense F32 matmul. Counts are independent.
    /// Output slots in `context` are skipped even when interleaved with inputs.
    fn multi_input_resources(
        inputs: &[MirParam],
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        per_lane: bool,
        output_element_ty: MirType,
        context: &IndexedViewKernelContext<'_>,
    ) -> Result<Vec<MirKernelResource>, MirAbiError> {
        let mut input_resources = Vec::new();
        for (binding, input) in inputs.iter().enumerate() {
            let genus = genus_param_layout(input.ty, validation)?;
            let (input_element_ty, input_element_count) = if genus.is_some() {
                // A genus is one structured parameter value, not a tensor of its fields;
                // its own layout must survive without elementwise compatibility checks.
                (input.ty, 1)
            } else if Self::is_kernel_scalar_input(input.ty, validation)? {
                // Indexed kernels may carry explicit scalar resources beside
                // their device-view inputs. The count-one resource is bound
                // and reflected like every other input; only tensor inputs
                // must satisfy indexed-view compatibility with the output.
                (
                    buffer_element_type(
                        input.ty,
                        validation,
                        context.allow_host_owned_tensor_entry,
                    )?,
                    buffer_element_count(input.ty, validation)?,
                )
            } else {
                let input_element_ty = device_view_element_type(
                    input.ty,
                    validation,
                    context.allow_host_owned_tensor_entry,
                )?;
                // A lane-form kernel indexes each tensor by its own lane
                // coordinates, so inputs and the output need not share an
                // element type or count.
                if !per_lane && !is_gather_ids_param(function, input, validation) {
                    require_indexed_element_compatibility(
                        function,
                        input_element_ty,
                        output_element_ty,
                        validation,
                        binding == 0,
                    )?;
                }
                let input_element_count =
                    device_view_element_count_or_runtime(input.ty, validation)?;
                (input_element_ty, input_element_count)
            };
            input_resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: input_binding(
                    binding,
                    context.output_position,
                    &context.extra_output_positions,
                )?,
                kind: genus.map_or(MirKernelResourceKind::StorageBuffer, |layout| {
                    MirKernelResourceKind::GenusParam {
                        size_bytes: layout.size,
                    }
                }),
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: input_element_ty,
                element_count: input_element_count,
                source_local: Some(input.local),
                source_name: param_source_name(input, context.interner),
                reduced_projection: None,
            });
        }
        Ok(input_resources)
    }

    /// Recognize the sequential output-parameter shape that dispatches one invocation.
    ///
    /// Require at least two parameters, a `vacuum` return, no `Lane` parameter or tensor recipe,
    /// and exactly one `mut` direct tensor parameter. Every parameter must be a direct tensor,
    /// admitted genus value, or device-safe scalar other than `u32`; the latter exclusion keeps
    /// positional invocation-index forms out. No whole-tensor elementwise statement may occur.
    ///
    /// This is a shape classifier, not shader-stage, control-flow, or complete type validation.
    /// Failed scalar/genus layout probes are nonmatches, not diagnostics. The caller supplies
    /// the matching type/layout context; a `true` result selects ABI synthesis rather than
    /// certifying that a backend can execute every statement.
    #[must_use]
    pub fn is_single_lane_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        Self::is_void_single_output_form(function, validation)
            && !body_has_tensor_elementwise(function)
    }

    /// Recognize an output-parameter shape that dispatches once per output element.
    ///
    /// Apply the same parameter/return/recipe restrictions as [`Self::is_single_lane_form`],
    /// but require a statement recognized by `body_has_tensor_elementwise`: elementwise
    /// collection arithmetic, tensor lifting, or a whole-place copy into a `mut` parameter.
    /// This tests presence, not that every statement has that form. Type correctness and
    /// later kernel-plan/target admission remain separate obligations.
    ///
    /// The matching validation context is required. Candidate layout failures yield `false`
    /// rather than diagnostics; no function or context state is modified.
    #[must_use]
    pub fn is_elementwise_output_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        Self::is_void_single_output_form(function, validation)
            && body_has_tensor_elementwise(function)
    }

    /// Shared declaration/recipe gate for sequential and elementwise output-parameter forms.
    ///
    /// Direct semantic tensor recognition is intentional here; other types must pass genus or
    /// scalar layout admission. Reject every scalar `u32`, not just a trailing one, to avoid
    /// confusing a positional invocation index with an ordinary broadcast input. Classification
    /// converts failed optional layout probes to `false` instead of exposing ABI errors.
    fn is_void_single_output_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        if function.params.len() < 2
            || is_lane_form(function)
            || !is_vacuum(function.return_ty, validation)
        {
            return false;
        }
        // A body carrying a tensor recipe (matmul, reduction, softmax, ...)
        // is that recipe's kernel, not a sequential one. The scalar `abs` /
        // `minimum` / `floor` / `sqrt` operations are not recipes.
        if crate::collection_ops::collection_ops_for_function(function)
            .into_iter()
            .any(crate::device_program_plans::is_recipe_op)
        {
            return false;
        }
        let is_tensor = |param: &MirParam| {
            matches!(
                validation.types.get(param.ty.semantic_id()),
                Type::Tensor(..)
            )
        };
        let mut mut_params = function
            .params
            .iter()
            .filter(|param| param.mode == MirParamMode::MutRef);
        let (Some(output), None) = (mut_params.next(), mut_params.next()) else {
            return false;
        };
        is_tensor(output)
            && function.params.iter().all(|param| {
                is_tensor(param)
                    || genus_param_layout(param.ty, validation).is_ok_and(|genus| genus.is_some())
                    || Self::is_kernel_scalar_input(param.ty, validation).is_ok_and(|scalar| {
                        scalar && require_u32_index(param.ty, validation).is_err()
                    })
            })
    }

    /// Route a classified no-index output form through the general indexed-view builder.
    ///
    /// The caller must supply an in-bounds output parameter position matching `context`.
    /// Excluding that parameter preserves the other inputs' declaration order. A sequential
    /// body gets a single invocation; a detected tensor-elementwise body retains per-element
    /// dispatch even though it shares this entry point and has no builtin index parameter.
    fn single_lane_kernel(
        function: &MirFunction,
        output_position: usize,
        context: IndexedViewKernelContext<'_>,
    ) -> Result<Self, MirAbiError> {
        let inputs: Vec<MirParam> = function
            .params
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != output_position)
            .map(|(_, param)| param.clone())
            .collect();
        Self::multi_input_indexed_view_kernel(
            function,
            &inputs,
            &function.params[output_position],
            &[],
            None,
            context,
        )
    }

    /// Borrow the primary input followed by `extra_inputs` in stored order.
    ///
    /// Always yields at least the primary input. Extra entries include synthetic scratch,
    /// extents, counts, and possibly an output-role fault record, so this is not a filter for
    /// read-only or input-role resources. It excludes accumulation buffers and does not sort
    /// by binding. Use [`Self::resources_by_binding`] for positional argument slots.
    pub fn input_resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        std::iter::once(&self.input).chain(self.extra_inputs.iter())
    }

    /// Append a resource to the signature's accumulation state without assigning its binding.
    ///
    /// Intended for read-write device state accumulated across a grid, such as partial
    /// gradients. The caller must supply the resource's kind, role, access, type/count metadata,
    /// and a nonconflicting binding, conventionally after output bindings. This method only
    /// pushes the supplied value: it performs no validation, rebinding, or capacity recheck.
    /// Accumulation entries appear last in [`Self::resources`], not [`Self::output_resources`].
    pub fn push_accumulation_buffer(&mut self, resource: MirKernelResource) {
        self.accumulation_buffers.push(resource);
    }

    /// Borrow the primary output followed by `extra_outputs` in stored order.
    ///
    /// For tuple returns this is tuple-element order; for multiple lane outputs it is mutable
    /// parameter order. Always yields at least one entry. This does not include accumulation
    /// buffers or output-role auxiliary resources stored in `extra_inputs`, and does not
    /// validate binding uniqueness on a manually constructed signature.
    pub fn output_resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        std::iter::once(&self.output).chain(self.extra_outputs.iter())
    }

    /// Borrow every resource in field order: primary/extra inputs, primary/extra outputs,
    /// then accumulation buffers.
    ///
    /// Includes every resource kind and access role, not just ordinary storage buffers.
    /// Synthetic inputs can have later bindings than outputs, and indexed output parameters
    /// can precede inputs, so this order is not positional argument order. No allocation or
    /// validation occurs; use [`Self::resources_by_binding`] when binding order matters.
    pub fn resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        self.input_resources()
            .chain(std::iter::once(&self.output))
            .chain(self.extra_outputs.iter())
            .chain(self.accumulation_buffers.iter())
    }

    /// Borrow all resources sorted by ascending binding index, allocating a temporary vector.
    ///
    /// This is the positional order for declared indexed-view resources even when an output
    /// precedes an input; synthetic resources follow at later assigned bindings. Sorting is
    /// stable for equal bindings, but does not detect duplicates, gaps, or multiple groups in
    /// manually constructed signatures. It sorts only by binding, not by `(group, binding)`.
    pub fn resources_by_binding(&self) -> impl Iterator<Item = &MirKernelResource> {
        let mut resources: Vec<&MirKernelResource> = self.resources().collect();
        resources.sort_by_key(|resource| resource.binding);
        resources.into_iter()
    }

    /// Borrow the first runtime element-count channel in `extra_inputs`, if present.
    ///
    /// `None` means no such stored resource: the shape may not need it, or optional synthesis
    /// may have lacked the `u32` carrier. This does not return per-axis tensor extents or tensor
    /// fault-count resources and does not search outputs or accumulation buffers. Builders here
    /// add at most one channel; a manually populated signature can hold more, but only the first
    /// is selected. Consumers must choose the appropriate static fallback or refusal policy.
    #[must_use]
    pub fn runtime_extent(&self) -> Option<&MirKernelResource> {
        self.extra_inputs
            .iter()
            .find(|resource| resource.kind == MirKernelResourceKind::RuntimeExtent)
    }

    /// Collect distinct builtin dependencies, parameter-bound first and then called builtins.
    ///
    /// Preserve first occurrence within those lists and remove exact duplicate enum values.
    /// An empty vector means neither list requests a builtin; no default invocation index or
    /// backend recipe dependency is inferred here. Emitters may add further dependencies.
    #[must_use]
    pub fn header_builtins(&self) -> Vec<MirKernelBuiltin> {
        combined_builtin_dependencies(
            self.builtin_inputs.iter().map(|input| input.builtin),
            &self.called_builtins,
        )
    }

    /// Classify the invocation-header facilities required by [`Self::header_builtins`].
    ///
    /// This combines parameter-bound and called dependencies without selecting target syntax
    /// or inferring backend-added dependencies. An empty list still sets global-invocation
    /// usage, reflecting the default header; all other usage flags remain false.
    #[must_use]
    pub fn builtin_usage(&self) -> MirKernelBuiltinUsage {
        MirKernelBuiltinUsage::from_builtins(&self.header_builtins())
    }

    /// Select a static dispatch axis for the emitter's chosen first header builtin.
    ///
    /// X and vector-id builtins select X, scalar Y/Z builtins select their respective axes,
    /// and workgroup-size constants fall back to X. Values exceeding `u32` saturate at
    /// `u32::MAX`; this method does not multiply workgroup/tile grids into thread coverage.
    /// Use [`Self::oob_guard_thread_coverage`] for checked global-id coverage of matmul grids.
    ///
    /// The builtin is explicit because an emitter can augment dependencies before choosing its
    /// header order. Runtime element-count channels, when used, override this static bound.
    #[must_use]
    pub fn oob_guard_limit(&self, first_builtin: MirKernelBuiltin) -> u32 {
        match first_builtin {
            // WorkgroupSize* are compile-time constants and never drive an OOB
            // guard; fall back to the X axis bound (same as pure-X invocation ids).
            MirKernelBuiltin::GlobalInvocationX
            | MirKernelBuiltin::GlobalInvocationId
            | MirKernelBuiltin::WorkgroupIdX
            | MirKernelBuiltin::WorkgroupId
            | MirKernelBuiltin::LocalInvocationIdX
            | MirKernelBuiltin::LocalInvocationId
            | MirKernelBuiltin::WorkgroupSizeX
            | MirKernelBuiltin::WorkgroupSizeY
            | MirKernelBuiltin::WorkgroupSizeZ => {
                u32::try_from(self.dispatch_size.x).unwrap_or(u32::MAX)
            }
            MirKernelBuiltin::GlobalInvocationY
            | MirKernelBuiltin::WorkgroupIdY
            | MirKernelBuiltin::LocalInvocationIdY => {
                u32::try_from(self.dispatch_size.y).unwrap_or(u32::MAX)
            }
            MirKernelBuiltin::GlobalInvocationZ
            | MirKernelBuiltin::WorkgroupIdZ
            | MirKernelBuiltin::LocalInvocationIdZ => {
                u32::try_from(self.dispatch_size.z).unwrap_or(u32::MAX)
            }
        }
    }

    /// Compute a checked global-invocation guard bound for this signature and its MIR body.
    ///
    /// `function` must be the body whose launch geometry this signature describes. For global
    /// X/Y/Z ids (vector global id selects X), matmul, quantized matmul, and grouped matmul use
    /// `dispatch_size * workgroup` on that axis because dispatch counts tiles/workgroups.
    /// Other bodies use the dispatch extent directly. Using a raw matmul grid as a thread
    /// limit would discard valid invocations within each tile.
    ///
    /// `None` means multiplication overflow or a global-axis extent outside `u32`; callers must
    /// refuse an unrepresentable guard rather than truncate it. Nonglobal builtins instead
    /// return `Some(Self::oob_guard_limit(...))`, retaining that method's saturating behavior.
    /// This is a static coverage bound, not a runtime resource length or rounded launch count.
    #[must_use]
    pub fn oob_guard_thread_coverage(
        &self,
        function: &MirFunction,
        first_builtin: MirKernelBuiltin,
    ) -> Option<u32> {
        let (extent, width) = match first_builtin {
            MirKernelBuiltin::GlobalInvocationX | MirKernelBuiltin::GlobalInvocationId => {
                (self.dispatch_size.x, u64::from(self.workgroup.x))
            }
            MirKernelBuiltin::GlobalInvocationY => {
                (self.dispatch_size.y, u64::from(self.workgroup.y))
            }
            MirKernelBuiltin::GlobalInvocationZ => {
                (self.dispatch_size.z, u64::from(self.workgroup.z))
            }
            _ => return Some(self.oob_guard_limit(first_builtin)),
        };
        let matmul_grid = kernel_has_collection_op(function, |op| {
            matches!(
                op,
                crate::MirCollectionOp::TensorMatMul
                    | crate::MirCollectionOp::TensorQuantizedMatMul
                    | crate::MirCollectionOp::TensorGroupedMatMul
            )
        });
        let threads = if matmul_grid {
            extent.checked_mul(width)?
        } else {
            extent
        };
        u32::try_from(threads).ok()
    }
}

/// Test for a statement that selects the whole-tensor elementwise output route.
///
/// Recognize elementwise collection calls, any tensor lift, or an unprojected assignment
/// into a `mut` parameter from an unprojected place. The copy case does not inspect types;
/// well-typed MIR must establish tensor compatibility. Presence anywhere in the block list
/// suffices: this is neither reachability analysis nor proof that the entire body is
/// elementwise. Recipe exclusion and output declaration checks occur in the caller.
fn body_has_tensor_elementwise(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::Collection(op) => {
                    crate::device_program_plans::is_elementwise_collection_op(*op)
                }
                MirIntrinsic::TensorLift(_) => true,
                _ => false,
            },
            MirStatementKind::Assign { place, value } => {
                place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Local(local)
                    if function.params.iter().any(|param| {
                        param.local == local && param.mode == MirParamMode::MutRef
                    }))
                    && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source))
                        if source.projections.is_empty())
            }
            _ => false,
        })
}
