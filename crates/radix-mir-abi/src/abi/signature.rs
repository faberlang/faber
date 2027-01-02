//! Recognize MIR compute-kernel entry forms and assign their target-neutral resource ABI.
//!
//! Inputs are a `MirFunction` and its matching `MirValidationContext`: semantic/index/layout IDs
//! must belong to those tables, local IDs to that function, and type aliases must be acyclic.
//! Named constructors also require the interner that owns the parameter symbols. This is ABI
//! admission, not whole-program MIR validation or a check of the function's shader-stage marker.
//!
//! Successful synthesis returns a `MirKernelSignature` with data bindings, builtin dependencies,
//! launch defaults, and any scratch, extent, or fault channels required by the recognized body.
//! Indexed resources retain declaration positions; returned tuple fields get distinct outputs.
//! In-place lane kernels alias the primary input/output slot. Auxiliary bindings follow the data
//! bindings, with fault metadata last. Iteration order is not necessarily binding order.
//!
//! Counts describe cells, not bytes. `RUNTIME_SHAPED_ELEMENT_COUNT` marks a launch-time count;
//! a dispatch extent of one can be a placeholder rather than a one-element tensor. Scan resources
//! can retain zero-length shapes, and prefix scratch uses zero for dispatcher-sized capacity.
//! Synthesis checks the supplied limit only for resources of kind `StorageBuffer`.
//!
//! Unsupported forms, missing required metadata, and checked size failures return `MirAbiError`
//! without emitting diagnostics or returning a partial signature. Optional recognizers distinguish
//! inapplicable forms from errors. Invalid arena IDs or interned symbols can panic on lookup.
//! The routines only construct in-memory metadata; they do not mutate MIR/arenas, access files,
//! launch processes, allocate device buffers, or execute kernels. Parameter-copy facts are cached
//! within each `ParameterAliases` value, not globally.
//!
//! `abi/resource.rs` owns view/layout admission; `abi/contract.rs` owns collection launch laws.
//! `abi/reflection.rs` and `abi/launch.rs` turn signatures into host-facing descriptions, while
//! `device_program` and `kernel_plan` assemble execution plans. Backend emission and actual
//! launch remain separate consumer responsibilities.

use crate::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirFunction,
    MirIntrinsic, MirLayoutKind, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProjection, MirScalarLayout, MirScanOp, MirStatementKind, MirTerminatorKind,
    MirType, MirValidationContext, MirValueKind,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

use super::{
    CollectionOpContract, DEFAULT_KERNEL_RESOURCE_GROUP, DEFAULT_STORAGE_BUFFER_LIMIT,
    ERR_INDEXED_VIEW_REQUIRES_INPUT, ERR_INDEXED_VIEW_RETURNS_VACUUM,
    ERR_KERNEL_IO_ELEMENT_MISMATCH, ERR_KERNEL_PARAM_RETURN_MISMATCH,
    ERR_KERNEL_RESOURCE_BINDING_OVERFLOW, ERR_KERNEL_RESULT_TUPLE_REQUIRED,
    ERR_KERNEL_RESULT_TUPLE_REQUIRES_INPUT, ERR_KERNEL_TENSOR_EXTENT_OPERAND,
    ERR_KERNEL_TENSOR_EXTENT_U32, MirAbiError, MirClassResourceOrigin, MirKernelBuiltin,
    MirKernelBuiltinInput, MirKernelBuiltinUsage, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirWorkgroupSize, RUNTIME_SHAPED_ELEMENT_COUNT, StorageBufferLimitRecord,
    apply_collection_op_contract, buffer_element_count, buffer_element_type,
    builtin_input_for_index_param, builtin_inputs_for_lane_params, called_builtins_for_function,
    collection_op_contract, combined_builtin_dependencies, device_view_element_count,
    device_view_element_count_or_runtime, device_view_element_type, dispatch_size_for_1d_elements,
    genus_param_layout, genus_uniform_layout, is_vacuum, kernel_element_byte_width,
    kernel_has_collection_op, param_source_name, reject_kernel_matrix_abi,
    require_same_element_type, require_u32_index, result_tuple_count, storage_buffer_limit_error,
    vector_param_layout,
};

/// Recognize a returned routed call surrounded only by whole-slot forwarding.
/// This prevents a mixed-shape ABI from admitting an unrelated computation.
fn returned_routed_contract(
    function: &MirFunction,
) -> Option<(
    &radix_types::routed_contraction::RoutedContraction,
    [MirLocalId; 4],
)> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Slot {
        Local(MirLocalId),
        Temp(crate::MirTempId),
    }
    fn place(place: &MirPlace) -> Option<Slot> {
        if !place.projections.is_empty() {
            return None;
        }
        Some(match place.base {
            MirPlaceBase::Local(id) => Slot::Local(id),
            MirPlaceBase::Temp(id) => Slot::Temp(id),
        })
    }
    fn operand(operand: &MirOperand) -> Option<Slot> {
        match operand {
            MirOperand::Place(p) => place(p),
            MirOperand::Temp(id) => Some(Slot::Temp(*id)),
            _ => None,
        }
    }
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    if function
        .params
        .iter()
        .any(|p| p.mode == MirParamMode::MutRef)
    {
        return None;
    }
    let mut known: Vec<(Slot, usize)> = function
        .params
        .iter()
        .enumerate()
        .map(|(index, p)| (Slot::Local(p.local), index))
        .collect();
    let mut result = None;
    let mut contract = None;
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place: dest, value } => {
                let MirValueKind::Operand(source) = &value.kind else {
                    return None;
                };
                let (dest, source) = (place(dest)?, operand(source)?);
                if known.iter().any(|(slot, _)| *slot == dest) {
                    return None;
                }
                let origin = if let Some(current) = result {
                    if source != current {
                        return None;
                    }
                    result = Some(dest);
                    usize::MAX
                } else {
                    known.iter().find(|(slot, _)| *slot == source)?.1
                };
                known.push((dest, origin));
            }
            MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } if contract.is_none() => {
                let MirIntrinsic::RoutedContraction(found) = &call.intrinsic else {
                    return None;
                };
                let mut used = vec![false; function.params.len()];
                let mut origins = Vec::with_capacity(4);
                if call.args.len() != 4 {
                    return None;
                }
                for arg in &call.args {
                    let slot = operand(arg)?;
                    let origin = known.iter().find(|(known, _)| *known == slot)?.1;
                    *used.get_mut(origin)? = true;
                    origins.push(function.params.get(origin)?.local);
                }
                if used.iter().any(|used| !used) {
                    return None;
                }
                let dest = place(dest)?;
                if known.iter().any(|(slot, _)| *slot == dest) {
                    return None;
                }
                known.push((dest, usize::MAX));
                result = Some(dest);
                contract = Some((found.as_ref(), origins.try_into().ok()?));
            }
            _ => return None,
        }
    }
    let MirTerminatorKind::Return(Some(value)) = &block.terminator.kind else {
        return None;
    };
    if operand(value) != result || result.is_none() {
        return None;
    }
    contract
}

/// Shared inputs for indexed-view construction after outputs and builtins are classified.
///
/// Output positions are measured only among resource-bearing parameters; trailing invocation
/// builtins consume no binding. The borrowed tables and optional interner must match the function.
struct IndexedViewKernelContext<'a> {
    /// Type/layout and validation-side facts from the same MIR snapshot.
    validation: &'a MirValidationContext<'a>,
    /// Already classified invocation parameters; empty for an implicit single-lane body.
    builtin_inputs: Vec<MirKernelBuiltinInput>,
    /// Owning symbol table, or `None` when source names are unavailable.
    interner: Option<&'a Interner>,
    /// Admit host-owned, host-locus tensors at a target entry, without moving their data.
    allow_host_owned_tensor_entry: bool,
    /// Lane entry whose actual launch domain is checked by device dispatch.
    allow_empty_lane: bool,
    /// Declared position of the output among the resource-bearing params.
    /// Every input resource binds at its declared position, skipping this
    /// slot, so the binding index is the parameter order (the dispatcher and
    /// the emitter agree on it). The positional `input*/output/index` shape
    /// puts the output after every input.
    output_position: u32,
    /// Declared positions of the further `mut` outputs of a lane-form kernel, or of a void
    /// non-lane kernel whose further outputs share the primary output's domain
    /// (`extra_outputs`, in declaration order). Empty for every other shape.
    extra_output_positions: Vec<u32>,
}

/// Find input `ordinal`'s declared slot, skipping the primary and additional output positions.
///
/// The caller supplies zero-based input order and output slots from one declaration. Rejects an
/// ordinal or resulting slot that does not fit `u32`; no resource or builtin is allocated here.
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

/// Whether `function` is a lane-form kernel (it carries the compiler-internal
/// `Lane` builtin parameter): tensors are read and written at lane coordinates,
/// not elementwise over one shared element type.
fn is_lane_form(function: &MirFunction) -> bool {
    function
        .params
        .iter()
        .any(|param| param.mode == MirParamMode::Lane)
}

/// Whether any statement or terminator reads a `mut` parameter local of `function`.
fn body_reads_mut_output(function: &MirFunction) -> bool {
    use crate::read_analysis::{statement_reads_local, terminator_reads_local};
    let mut_outputs: Vec<MirLocalId> = function
        .params
        .iter()
        .filter(|param| param.mode == MirParamMode::MutRef)
        .map(|param| param.local)
        .collect();
    function.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            mut_outputs
                .iter()
                .any(|&local| statement_reads_local(statement, local))
        }) || mut_outputs
            .iter()
            .any(|&local| terminator_reads_local(&block.terminator.kind, local))
    })
}

/// Whether two interned shape expressions have one form. Every axis of a tuple is compared
/// through the type table, so separately interned shapes of one shape compare equal; two
/// runtime-shaped parameters share a domain only when their symbolic shapes are equal.
fn same_index_expr(types: &TypeTable, left: IndexId, right: IndexId) -> bool {
    match (types.get_index(left), types.get_index(right)) {
        (IndexExpr::Tuple(axes), IndexExpr::Tuple(other)) => {
            axes.len() == other.len()
                && axes
                    .iter()
                    .zip(other)
                    .all(|(&axis, &other)| same_index_expr(types, axis, other))
        }
        (shape, other) => shape == other,
    }
}

/// Whether a further `mut` output shares the primary output's iteration domain.
///
/// A shared domain is the same element type and the same resolved shape expression with a
/// statically known element count: one per-element dispatch then covers both outputs exactly.
/// `MirType` identity is not consulted, since separately lowered parameters of one shape are
/// distinct types. Runtime-shaped or differing domains prove nothing, so an equal element count
/// alone never admits a second output.
#[must_use]
pub fn same_output_domain(
    output: &MirParam,
    extra: &MirParam,
    validation: &MirValidationContext<'_>,
) -> bool {
    let domain = |param: &MirParam| match validation.types.get(param.ty.semantic_id()) {
        Type::Tensor(element, shape) => Some((*element, *shape)),
        _ => None,
    };
    matches!((domain(output), domain(extra)), (Some((element, shape)), Some((other, other_shape)))
        if element == other && same_index_expr(&validation.types, shape, other_shape))
        && matches!(
            device_view_element_count_or_runtime(extra.ty, validation),
            Ok(count) if count != RUNTIME_SHAPED_ELEMENT_COUNT
        )
}

fn require_valid_class_meta(
    param_ty: MirType,
    def_id: radix_hir::DefId,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    // Declared generic parameters are expected on a specialized application: its own arguments
    // bind them, and the layout resolver instantiates the field types per application. Only an
    // unapplied generic genus stays refused.
    let applied = crate::class_param::applied_class_of_type(param_ty, validation)
        .is_some_and(|applied| applied.args.is_some());
    let refusal = if validation.opaque_structs.contains(&def_id) {
        Some(crate::StructLayoutRefusal::OpaqueClass)
    } else if !applied
        && validation
            .struct_type_params
            .get(&def_id)
            .is_some_and(|params| !params.is_empty())
    {
        Some(crate::StructLayoutRefusal::Generic)
    } else if !validation.struct_fields.contains_key(&def_id) {
        Some(crate::StructLayoutRefusal::UnknownFields)
    } else if validation
        .struct_field_order
        .get(&def_id)
        .is_none_or(Vec::is_empty)
    {
        Some(crate::StructLayoutRefusal::EmptyClass)
    } else {
        None
    };
    if let Some(refusal) = refusal {
        Err(MirAbiError::new(format!(
            "device genus parameter: {}",
            refusal.reason()
        )))
    } else {
        Ok(())
    }
}

/// The dense matmul glyph admits BF16 weights only in the first input slot;
/// the result and all F32 peers retain their ordinary strict element rule.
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

/// Recognize a direct `i32` or `u32` tensor parameter used as the second operand of `TensorGather`.
///
/// Gather IDs select table rows rather than flow elementwise into the result, so these parameters
/// bypass the output-element compatibility check. This predicate checks the direct tensor element
/// type and a whole-local operand match, not rank, count, or aliases; the gather plan owns shape
/// validation. Any matching gather statement in stored block order suffices.
fn is_gather_ids_param(
    function: &MirFunction,
    param: &MirParam,
    validation: &MirValidationContext<'_>,
) -> bool {
    let is_integer_tensor = matches!(
        validation.types.get(param.ty.semantic_id()),
        Type::Tensor(element, _)
            if matches!(
                validation.types.get(*element),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U32 | NumericWidth::I32)
            )
    );
    if !is_integer_tensor {
        return false;
    }
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            if crate::collection_ops::statement_collection_op(statement).is_none_or(|op| {
                !matches!(
                    op,
                    crate::MirCollectionOp::TensorGather
                        | crate::MirCollectionOp::TensorIndexedGather
                )
            }) {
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

/// Host-visible name of the whole-dispatch `u32` count channel.
///
/// The count is independent of payload cell width; each data resource retains its own element
/// type. It has no source local because the host, not a declared parameter, supplies the value.
const RUNTIME_EXTENT_RESOURCE_NAME: &str = "runtime_extent";

/// Build a read-only, count-one extent channel at the caller's selected free binding.
///
/// `extent_ty` must name the existing scalar `u32` type in the signature's type table; this helper
/// does not check it. The synthetic channel is carried in `extra_inputs`, not as a MIR parameter.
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
        class_origin: None,
    }
}

/// Return one past the highest binding exposed by `resources()`, or zero for an empty iterator.
///
/// Callers must leave room in `u32`: the increment is unchecked, unlike `input_binding`'s checked
/// positional allocator. Bindings are compared without regard to group; synthesized groups are
/// zero.
fn next_free_binding(signature: &MirKernelSignature) -> u32 {
    signature
        .resources()
        .map(|resource| resource.binding)
        .max()
        .map_or(0, |binding| binding + 1)
}

/// Read a scan's tensor rank without requiring literal axis extents.
///
/// A tuple contributes its axis count; a scalar index expression denotes rank one. `None` means
/// an inferred or unspecified shape, so the caller cannot cross-check the declared scan rank.
fn scan_tensor_rank(shape: radix_types::IndexId, types: &TypeTable) -> Option<usize> {
    Some(match types.get_index(shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.len(),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Divide { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. } => 1,
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => return None,
    })
}

/// Find a tensor shape through access markers and type aliases.
///
/// Returns `None` for a non-tensor leaf. IDs must belong to `validation.types`, and alias chains
/// must be acyclic; this structural query neither evaluates extents nor validates storage.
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

/// Count scan cells while preserving empty and runtime-shaped tensors.
///
/// A literal zero axis yields zero even when another axis is dynamic. Otherwise an unresolved
/// extent, inferred shape, or unspecified shape yields `RUNTIME_SHAPED_ELEMENT_COUNT`. Non-tensors,
/// invalid dimension expressions, and a literal product overflowing `u64` return `MirAbiError`.
/// The signature keeps a nonzero dispatch placeholder separately from this resource count.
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
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Divide { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. } => vec![shape],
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

/// Attach an optional whole-dispatch count channel for host-sized elementwise launches.
///
/// Without a collection operation, primary input/output counts of one qualify. Runtime-shaped
/// whole-tensor output-parameter bodies also qualify when no collection launch contract applies.
/// A static bound of one would otherwise discard all but the first host-dispatched invocation.
/// Whole-grid reductions and scans are excluded even for singleton inputs: their dispatcher owns
/// scratch and launch geometry, so an inserted count channel would shift collective bindings.
///
/// Only an existing `number<u32>` type is used; if absent, leave the signature unchanged. This
/// fallback is deliberate here, unlike required tensor-axis/fault channels, which return errors.
/// The type table is never extended, and callers must not invoke this twice on one signature.
fn maybe_append_runtime_extent(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) {
    // Collective binding order must not depend on whether a source happens to have one cell.
    if grid_reduce_node(function).is_some() || scan_node(function).is_some() {
        return;
    }
    let runtime_shaped = signature
        .resources()
        .any(MirKernelResource::is_runtime_shaped);
    // Elementwise collection statements need a per-call bound, but a recipe with its own
    // launch contract must not be reinterpreted as a generic elementwise dispatch.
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
        .find_sized_numeric(Primitive::Int, NumericWidth::U32)
    else {
        return;
    };
    let binding = next_free_binding(signature);
    signature
        .extra_inputs
        .push(runtime_extent_resource(binding, extent_ty));
}

/// Packed by-value vectors in lane and sequential bodies use scalar lane buffers.
fn single_lane_vector_param(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    let Ok(layout) = validation.layouts.layout_for_type(ty) else {
        return false;
    };
    let crate::MirLayoutKind::DeviceVector(vector) = layout.kind else {
        return false;
    };
    crate::tensor_type::is_kernel_element_layout(vector.element)
        && (matches!(vector.width, 2 | 4)
            || (vector.width == 3 && vector.element.size_bits() == 32))
}

/// Find the first whole-grid reduction in stored statement order.
///
/// Returns its node and optional alias-resolved source local, or `None` if no such call exists. This does
/// not itself prove lane form, parameter membership, or absence of projections on the source.
pub fn grid_reduce_node(
    function: &MirFunction,
) -> Option<(&crate::MirFilumReduceOp, Option<MirLocalId>)> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            let crate::MirIntrinsic::ThreadReduce(thread) = &call.intrinsic else {
                return None;
            };
            if thread.form != crate::MirFilumForm::Grid {
                return None;
            }
            if thread.virtual_domain.is_some() {
                return Some((thread, None));
            }
            let Some(MirOperand::Place(place)) = call.args.first() else {
                return None;
            };
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            Some((thread, Some(ParameterAliases::new(function).resolve(local))))
        })
}

/// Collect tensor parameters needing bounds metadata for whole-grid reduction helper reads.
///
/// Uses the reduction's term capture run followed by grouped-key capture runs, retaining each
/// alias-resolved parameter local once in encounter order. The IDs belong to `function`, not to
/// the helper. `validation` must contain the same type arena and `grid_reduce_helper_indexes` facts
/// as the function's analysis. A known helper summary filters out captures not listed as indexed;
/// a missing summary or indirect helper conservatively retains every direct tensor capture.
///
/// Only unprojected local-place captures whose resolved parameter has a direct `Type::Tensor`
/// are retained. Multiple reduction calls are not disambiguated: capture counts come from the
/// recognized grid node, while operands come from the first reduction call. The result is empty
/// when no qualifying grid reduction/capture is found. This is metadata discovery, not validation
/// of the helper or a guarantee that every read is in bounds.
///
/// # Panics
///
/// Invalid semantic type IDs panic during arena lookup. Supply the function's matching tables.
#[must_use]
pub fn grid_reduce_helper_tensors(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Vec<MirLocalId> {
    grid_reduce_capture_tensors(function, validation, true)
}

/// The tensor parameters a whole-grid reduction captures into its term and
/// key helpers, alias-resolved, once each, in encounter order.
///
/// With `only_indexed`, a capture is kept only when the helper's index summary
/// lists it as an unproven read (or no summary exists): the bounds-metadata
/// set `grid_reduce_helper_tensors` returns. Without it, every direct tensor
/// capture is kept, which is the set whose run-time extents a helper needs to
/// linearize any index, proven or not.
fn grid_reduce_capture_tensors(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    only_indexed: bool,
) -> Vec<MirLocalId> {
    let Some((thread, _)) = grid_reduce_node(function) else {
        return Vec::new();
    };
    let Some(call) = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, crate::MirIntrinsic::ThreadReduce(_)) =>
            {
                Some(call)
            }
            _ => None,
        })
    else {
        return Vec::new();
    };
    let args = &call.args;
    let key_operands: usize = thread.group.as_ref().map_or(0, |group| {
        group.keys.iter().map(|key| key.captures as usize + 1).sum()
    });
    // Capture runs as `(start, count)` in the node's operand list.
    let mut runs = Vec::new();
    if let Some(domain) = &thread.virtual_domain {
        let term = thread.term_captures.unwrap_or(0) as usize;
        let predicate = domain.predicate_captures as usize;
        let prefix = usize::from(domain.has_fallback);
        runs.push((prefix, term));
        runs.push((prefix + term + 1, predicate));
    } else if let Some(captures) = thread.term_captures {
        let captures = captures as usize;
        if let Some(function_at) = args.len().checked_sub(key_operands + 1)
            && let Some(start) = function_at.checked_sub(captures)
        {
            runs.push((start, captures));
        }
    }
    if let Some(group) = &thread.group {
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
            if only_indexed
                && let Some(indexed) = indexed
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

/// Find the first scan call with a local-place source in stored statement order.
///
/// Returns its node and alias-resolved source local, or `None` if no such call exists. Parameter
/// membership and source shape are checked by the signature constructor, not this query.
pub fn scan_node(function: &MirFunction) -> Option<(&MirScanOp, MirLocalId)> {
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

/// Derive scratch-cell packing for a scan's operation and rank.
///
/// Count and boolean scans require an existing `u32` summary carrier; other operations use the
/// result element. Missing/non-scalar layouts return errors. An unsupported scalar byte-width
/// query currently falls back to four bytes; extrema packing adds the layout's `seen` state.
pub fn scan_partial_layout(
    scan: &MirScanOp,
    validation: &MirValidationContext<'_>,
) -> Result<crate::abi::kernel_vocabulary::GridReducePartialLayout, MirAbiError> {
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
    Ok(
        crate::abi::kernel_vocabulary::GridReducePartialLayout::for_op(
            scan.op,
            value_bytes,
            scan.rank,
        ),
    )
}

/// Append prefix then summary scratch after the scan's declared resources.
///
/// No scan leaves the signature unchanged. Group capacity is the checked product of literal axis
/// extents; zero groups, overflow, missing carriers, or non-scalar result layouts are errors.
/// Prefix capacity zero means the dispatcher must size it from the launch source; summary capacity
/// is the fixed partials cap multiplied by group count. Every scan stage must use this binding
/// order.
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
    let blocks_cap = crate::abi::kernel_vocabulary::GRID_REDUCE_PARTIALS_CAP;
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
        class_origin: None,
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
        class_origin: None,
    });
    Ok(())
}

/// Choose an existing summary carrier without interning a new type.
///
/// Count, all, and any require `number<u32>` or return an ABI error; other scans carry their
/// result element type, whose layout is checked separately by the scratch-layout caller.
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
            .find_sized_numeric(Primitive::Int, NumericWidth::U32)
            .map(MirType::semantic)
            .ok_or_else(|| MirAbiError::new("scan boolean/count summary requires a u32 carrier"));
    }
    Ok(scan.result_element_ty)
}

/// Compute whole-grid reduction scratch packing from operation, coordinate rank, and carrier.
///
/// Grouped sum uses the grouped result element; grouped count requires an existing `u32`; other
/// forms use the term type. Rank above 255 or a missing count carrier returns an error. Missing,
/// non-scalar, or unsupported-width carrier layouts currently fall back to a four-byte value.
pub fn grid_reduce_partial_layout(
    thread: &crate::MirFilumReduceOp,
    validation: &MirValidationContext<'_>,
) -> Result<crate::abi::kernel_vocabulary::GridReducePartialLayout, MirAbiError> {
    let rank = u8::try_from(thread.coordinates.len())
        .map_err(|_| MirAbiError::new("grid reduce rank exceeds 255"))?;
    let partial_ty = match (thread.group.as_ref(), thread.op) {
        (Some(group), crate::MirReduceOp::Sum) => group.result_element_ty,
        (Some(_), crate::MirReduceOp::Count) => MirType::semantic(
            validation
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::U32)
                .ok_or_else(|| MirAbiError::new("grouped count needs a u32 partial carrier"))?,
        ),
        _ => thread.term_ty,
    };
    let value_bytes = match validation.layouts.layout_for_type(partial_ty) {
        Ok(layout) if thread.virtual_domain.is_some() => match layout.kind {
            MirLayoutKind::Scalar(MirScalarLayout::Bool | MirScalarLayout::F32) => 4,
            MirLayoutKind::Scalar(
                MirScalarLayout::I8
                | MirScalarLayout::I16
                | MirScalarLayout::I32
                | MirScalarLayout::I64
                | MirScalarLayout::I128
                | MirScalarLayout::U8
                | MirScalarLayout::U16
                | MirScalarLayout::U32
                | MirScalarLayout::U64
                | MirScalarLayout::U128
                | MirScalarLayout::F64,
            ) => 8,
            _ => {
                return Err(MirAbiError::new(
                    "virtual grid reduction has no supported partial carrier",
                ));
            }
        },
        Ok(layout) => match layout.kind {
            MirLayoutKind::Scalar(scalar) => {
                u32::from(kernel_element_byte_width(scalar).unwrap_or(4))
            }
            _ => 4,
        },
        Err(_) => 4,
    };
    let mut layout = crate::abi::kernel_vocabulary::GridReducePartialLayout::for_op(
        thread.op,
        value_bytes,
        rank,
    );
    if thread.virtual_domain.is_some() {
        // The virtual recipe records presence separately for every partial, even for identity folds.
        layout.seen = true;
        if thread.op == crate::MirReduceOp::Count {
            layout.value_bytes = 8;
        }
    }
    Ok(layout)
}

/// Append dispatcher-owned whole-grid reduction partials after declared data resources.
///
/// No grid reduction leaves the signature unchanged. Capacity is the fixed partials cap times the
/// checked bucket-count product. Overflow or a missing grouped-count carrier returns an ABI error;
/// tensor-axis and fault metadata are appended afterward by the coordinating constructor.
fn append_partials_scratch_resource(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let Some((thread, _)) = grid_reduce_node(function) else {
        return Ok(());
    };
    let layout = grid_reduce_partial_layout(thread, validation)?;
    let group_count = thread
        .group
        .as_ref()
        .map_or(Some(1), |group| {
            group
                .dimensions
                .iter()
                .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
        })
        .ok_or_else(|| MirAbiError::new("grid reduction bucket count overflows"))?;
    let partial_slots = u64::from(crate::abi::kernel_vocabulary::GRID_REDUCE_PARTIALS_CAP)
        .checked_mul(group_count)
        .and_then(|slots| u32::try_from(slots).ok())
        .ok_or_else(|| MirAbiError::new("grid reduction partial slot count overflows u32"))?;
    let partial_ty = match (thread.group.as_ref(), thread.op) {
        (Some(group), crate::MirReduceOp::Sum) => group.result_element_ty,
        (Some(_), crate::MirReduceOp::Count) => MirType::semantic(
            validation
                .types
                .find_sized_numeric(Primitive::Int, NumericWidth::U32)
                .ok_or_else(|| MirAbiError::new("grouped count needs a u32 partial carrier"))?,
        ),
        _ => thread.term_ty,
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
        class_origin: None,
    });
    Ok(())
}

/// Collect `(local, optional field, axis)` operands of explicit `TensorExtent` values for alias
/// resolution.
///
/// Repeated reads are retained here; `append_tensor_extent_resources` deduplicates after resolving
/// locals to parameters. Any non-whole-local, non-`local.field` operand sets a rejection flag.
struct TensorExtentReads {
    /// Encounter-order reads; parameter membership has not yet been established.
    reads: Vec<(MirLocalId, Option<Symbol>, u32)>,
    /// Temp definitions copying `Local.field` directly, so `s.field.extent(k)` resolves if lowered
    /// through a temporary.
    temp_fields: handroll::FxHashMap<crate::MirTempId, (MirLocalId, Symbol)>,
    /// An operand cannot be represented by a whole local or `local.field`, even before resolution.
    non_parameter_operand: bool,
}

impl crate::visit::MirVisitor for TensorExtentReads {
    fn visit_stmt(&mut self, stmt: &crate::MirStatement) {
        if let MirStatementKind::Assign { place, value } = &stmt.kind
            && place.projections.is_empty()
            && let MirPlaceBase::Temp(temp) = place.base
            && let MirValueKind::Operand(MirOperand::Place(src)) = &value.kind
            && let MirPlaceBase::Local(local) = src.base
            && let [MirProjection::Field(field)] = src.projections.as_slice()
        {
            self.temp_fields.entry(temp).or_insert((local, *field));
        }
        crate::visit::walk_stmt(self, stmt);
    }

    /// Record explicit extent operands, then keep walking so nested operands remain visible.
    fn visit_value(&mut self, value: &crate::MirValue) {
        if let crate::MirValueKind::TensorExtent { tensor, axis } = &value.kind {
            match tensor {
                MirOperand::Place(place) => match (&place.base, place.projections.as_slice()) {
                    (MirPlaceBase::Local(local), []) => {
                        self.reads.push((*local, None, *axis));
                    }
                    (MirPlaceBase::Local(local), [MirProjection::Field(field)]) => {
                        self.reads.push((*local, Some(*field), *axis));
                    }
                    (MirPlaceBase::Temp(temp), []) if self.temp_fields.contains_key(temp) => {
                        let (local, field) = self.temp_fields[temp];
                        self.reads.push((local, Some(field), *axis));
                    }
                    _ => self.non_parameter_operand = true,
                },
                MirOperand::Temp(temp) if self.temp_fields.contains_key(temp) => {
                    let (local, field) = self.temp_fields[temp];
                    self.reads.push((local, Some(field), *axis));
                }
                _ => self.non_parameter_operand = true,
            }
        }
        crate::visit::walk_value(self, value);
    }
}

/// Assignment-only write classification for one local, used by `ParameterAliases`.
#[derive(Clone, Copy)]
enum AliasWrites {
    /// Exactly one assignment, a whole copy of this other local.
    Copy(MirLocalId),
    /// Any other assignment pattern: several assignments, a projected store, or a
    /// value that is not a whole-local copy.
    Other,
}

/// Lazy whole-local copy-chain facts for one borrowed MIR function.
///
/// Composition can bind helper parameters by copying caller locals. Resolving those copies back
/// to an entry parameter lets resource and bounds analyses associate them with one ABI binding.
/// Only `Assign` statements contribute write facts: exactly one whole-local copy is followed;
/// multiple assignments, projected destinations, and other assigned values stop a chain. This is
/// not general alias analysis, control-flow/dominance analysis, or a proof about writes by calls,
/// constructors, or indirect mutation. Consumers must establish any stronger immutability facts.
///
/// Locals are function-scoped. The immutable borrow keeps the cached scan tied to that function
/// snapshot. The first non-parameter query scans all block statements once; direct parameter
/// queries do not initialize the cache. No external state, MIR, or type table is mutated.
pub struct ParameterAliases<'a> {
    /// Function snapshot that defines the local namespace and bounds copy-chain walks.
    function: &'a MirFunction,
    /// Lazily computed assignment facts, shared by repeated queries on this value only.
    writes: std::sync::OnceLock<handroll::FxHashMap<MirLocalId, AliasWrites>>,
}

impl<'a> ParameterAliases<'a> {
    /// Borrow `function` for copy-chain queries without scanning it yet.
    ///
    /// The cache is initially empty. No type/layout/interner companion is needed, since only local
    /// identities and assignment shapes are inspected.
    #[must_use]
    pub fn new(function: &'a MirFunction) -> Self {
        Self {
            function,
            writes: std::sync::OnceLock::new(),
        }
    }

    /// Cache assignment-only write facts across every stored block, including unreachable blocks.
    ///
    /// A second assignment invalidates a copy regardless of control-flow order. Other statement
    /// kinds are deliberately not modeled by these facts, so callers cannot treat them as a full
    /// write set.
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

    /// Follow whole-local copy assignments until a parameter or an unresolvable local is reached.
    ///
    /// Parameters return unchanged without scanning. Missing write facts, multiple assignments, and
    /// non-copy assignments stop at the current local, which need not be the original argument. The
    /// walk is bounded by the number of declared locals plus parameters: a cycle returns the local
    /// at that bound, not a distinguished failure value or a guaranteed canonical cycle member.
    /// Callers requiring a parameter must check membership in `function.params` after resolution.
    /// Unknown local IDs are not rejected and can simply return unchanged.
    #[must_use]
    pub fn resolve(&self, local: MirLocalId) -> MirLocalId {
        let function = self.function;
        let mut current = local;
        // Acyclic chains fit within the declared local/parameter count; the same bound also
        // guarantees termination for malformed or cyclic copy graphs without a visited set.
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

/// Append count-one `u32` channels for parameter axes needed by the body and collective helpers.
///
/// Includes explicit `TensorExtent` reads, implicit dynamic axes used by matmul/gather/softmax,
/// and all scan source/capture axes. Resolve copies before sorting by parameter declaration order
/// and ascending axis, then deduplicate. Each `TensorAxisExtent` identifies the data binding and
/// axis it describes. No reads and no scan leave the signature unchanged.
///
/// Non-local explicit operands, unresolved parameter/storage bindings, invalid scan capture
/// shapes, or a missing `u32` carrier return errors. The coordinating constructor discards the
/// partially extended signature on failure. Scratch resources must already have been appended.
fn append_tensor_extent_resources(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    use crate::visit::MirVisitor;
    let mut collected = TensorExtentReads {
        reads: Vec::new(),
        temp_fields: handroll::FxHashMap::default(),
        non_parameter_operand: false,
    };
    collected.visit_function(function);
    collect_routed_runtime_reads(function, &mut collected.reads);
    collect_matmul_runtime_reads(function, validation, &mut collected.reads);
    collect_gather_runtime_reads(function, validation, &mut collected.reads);
    collect_rowop_runtime_reads(function, validation, &mut collected.reads);
    collect_attention_runtime_reads(function, validation, &mut collected.reads);
    collect_elementwise_runtime_reads(function, validation, &mut collected.reads);
    if collected.non_parameter_operand {
        return Err(MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND));
    }
    collect_grid_reduce_capture_reads(function, validation, &mut collected.reads);
    let scan = scan_node(function);
    if collected.reads.is_empty() && scan.is_none() {
        return Ok(());
    }
    let aliases = ParameterAliases::new(function);
    let field_order_of = |local: MirLocalId, field: Option<Symbol>| -> usize {
        let Some(field) = field else {
            return 0;
        };
        let Some(param) = function.params.iter().find(|param| param.local == local) else {
            return usize::MAX;
        };
        let Some(def_id) = crate::class_param::struct_def_of_type(param.ty, validation) else {
            return usize::MAX;
        };
        validation
            .struct_field_order
            .get(&def_id)
            .and_then(|fields| fields.iter().position(|candidate| *candidate == field))
            .map_or(usize::MAX, |index| index + 1)
    };
    let mut ordered = std::collections::BTreeSet::new();
    for (local, field, axis) in collected.reads {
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
        ordered.insert((
            parameter,
            field_order_of(local, field),
            local,
            field.map(|field| field.0),
            axis,
        ));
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
            ordered.insert((parameter, 0, local, None, axis));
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
    for (_, _, local, field, axis) in ordered {
        let field = field.map(Symbol);
        let tensor_binding = signature
            .resources()
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(local)
                    && resource.source_field() == field
            })
            .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?
            .binding;
        push_axis_extent_resource(signature, tensor_binding, axis, validation)?;
    }
    if kernel_has_collection_op(function, |op| op == MirCollectionOp::TensorBatchedAttention)
        && signature
            .resources()
            .any(MirKernelResource::is_runtime_shaped)
        && !signature
            .resources()
            .any(|resource| resource.kind == MirKernelResourceKind::RuntimeExtent)
        && let Some(extent_ty) = validation
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::U32)
    {
        let binding = next_free_binding(signature);
        signature
            .extra_inputs
            .push(runtime_extent_resource(binding, extent_ty));
    }
    Ok(())
}

/// Collect the run-time axes of tensors a whole-grid reduction's term or key
/// helper indexes at rank two or more.
///
/// A helper indexes a captured tensor with its own coordinates (`key[[i, j]]`),
/// so it needs that tensor's trailing extents to linearize the index, as a scan
/// capture does. The kernel body never reads them as `TensorExtent` values, so
/// without this the signature binds extents only for tensors the body names,
/// and a capture that shares the source's run-time shape has none. Rank-one
/// captures linearize without an extent and add nothing. Literal axes add
/// nothing. Every tensor capture counts, including one whose reads are proven
/// in range and so carry no bounds metadata: the offset still needs the extent.
fn collect_grid_reduce_capture_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    for local in grid_reduce_capture_tensors(function, validation, false) {
        let Some(ty) = crate::local_ty::local_ty(function, local) else {
            continue;
        };
        let Ok(dims) = crate::tensor_type::tensor_dims(ty, validation) else {
            continue;
        };
        if dims.len() < 2 {
            continue;
        }
        for (axis, dim) in dims.iter().enumerate() {
            if matches!(dim, crate::tensor_type::Dim::Runtime)
                && let Ok(axis) = u32::try_from(axis)
            {
                reads.push((local, None, axis));
            }
        }
    }
}

/// Collect dynamic axes consumed by pointwise tensor operations. Runtime
/// rank-extension broadcasts need the source's actual trailing width at
/// the same launch as the output element count.
fn collect_elementwise_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    let aliases = ParameterAliases::new(function);
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        let Some(op) = crate::collection_ops::statement_collection_op(statement) else {
            continue;
        };
        let operand_count = match op {
            MirCollectionOp::TensorAdd
            | MirCollectionOp::TensorSub
            | MirCollectionOp::TensorMul
            | MirCollectionOp::TensorDiv => 2,
            MirCollectionOp::TensorShift => 1,
            _ => continue,
        };
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        for operand in call.args.iter().take(operand_count) {
            let MirOperand::Place(place) = operand else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirPlaceBase::Local(local) = place.base else {
                continue;
            };
            let resolved = aliases.resolve(local);
            if !function.params.iter().any(|param| param.local == resolved) {
                continue;
            }
            let Some(ty) = crate::local_ty::local_ty(function, resolved) else {
                continue;
            };
            let Ok(dims) = crate::tensor_type::tensor_dims(ty, validation) else {
                continue;
            };
            for (axis, dim) in dims.iter().enumerate() {
                if matches!(dim, crate::tensor_type::Dim::Runtime)
                    && let Ok(axis) = u32::try_from(axis)
                {
                    reads.push((resolved, None, axis));
                }
            }
        }
    }
}

/// Collect every dynamic axis read by batched attention operands. Projection
/// rows and fused-prefix Q/K/V shapes are consumed by the Metal body even
/// though they are not explicit MIR `TensorExtent` reads.
fn collect_attention_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention) {
            continue;
        }
        for operand in call
            .args
            .iter()
            .take_while(|operand| matches!(operand, MirOperand::Place(_)))
        {
            let MirOperand::Place(place) = operand else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirPlaceBase::Local(local) = place.base else {
                continue;
            };
            let Some(ty) = crate::local_ty::local_ty(function, local) else {
                continue;
            };
            let Ok(dims) = crate::tensor_type::tensor_dims(ty, validation) else {
                continue;
            };
            for (axis, dim) in dims.iter().enumerate() {
                if matches!(dim, crate::tensor_type::Dim::Runtime)
                    && let Ok(axis) = u32::try_from(axis)
                {
                    reads.push((local, None, axis));
                }
            }
        }
    }
}

/// Collect all tensor axes needed by a scan term/key capture into the enclosing kernel ABI.
///
/// Non-tensor captures need no channel. Tensor captures must resolve to declared parameters with
/// known rank; missing local/temp types, non-parameter tensors, or inferred rank return errors.
/// The ordered set merges repeated axes with those required by the scan's own source.
fn append_scan_capture_extents(
    operand: &MirOperand,
    function: &MirFunction,
    aliases: &ParameterAliases<'_>,
    validation: &MirValidationContext<'_>,
    ordered: &mut std::collections::BTreeSet<(usize, usize, MirLocalId, Option<u32>, u32)>,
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
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Divide { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. } => 1,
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
            0,
            local,
            None,
            u32::try_from(axis).map_err(|_| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_OPERAND))?,
        ));
    }
    Ok(())
}

/// Append a subchain gather's runtime table axes, then its runtime IDs axes, in axis order.
///
/// Uses caller-supplied tensor bindings so the subchain header matches whole-function extent
/// metadata. Literal dimensions add nothing. Missing `u32` returns an error; earlier appended
/// channels remain on error. The caller must avoid duplicating existing channels.
pub fn append_gather_axis_extent_resources(
    signature: &mut MirKernelSignature,
    table_dims: &[crate::tensor_type::Dim],
    ids_dims: &[crate::tensor_type::Dim],
    table_binding: u32,
    ids_binding: u32,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    append_tensor_axis_extent_resources(signature, table_dims, table_binding, validation)?;
    append_tensor_axis_extent_resources(signature, ids_dims, ids_binding, validation)
}

/// Append a count-one `u32` channel for each runtime axis, linked to `tensor_binding`.
///
/// Literal axes add nothing. The caller supplies valid dimensions and an existing tensor binding;
/// this helper does not verify that binding or deduplicate channels. Missing `u32` returns an
/// error after any preceding mutations. Axis ordinals not representable as `u32` are skipped.
pub fn append_tensor_axis_extent_resources(
    signature: &mut MirKernelSignature,
    dims: &[crate::tensor_type::Dim],
    tensor_binding: u32,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    for axis in dims.iter().enumerate().filter_map(|(axis, dim)| {
        matches!(dim, crate::tensor_type::Dim::Runtime)
            .then(|| u32::try_from(axis).ok())
            .flatten()
    }) {
        push_axis_extent_resource(signature, tensor_binding, axis, validation)?;
    }
    Ok(())
}

/// Append one read-only tensor-axis channel at the next binding after all existing resources.
///
/// Requires an existing `number<u32>` type or returns an ABI error before mutation. The tensor
/// binding and zero-based axis are carried unchanged; their validity is the caller's obligation.
fn push_axis_extent_resource(
    signature: &mut MirKernelSignature,
    tensor_binding: u32,
    axis: u32,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let extent_ty = validation
        .types
        .find_sized_numeric(Primitive::Int, NumericWidth::U32)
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
        class_origin: None,
    });
    Ok(())
}

/// A gather recipe consumes each run-time table axis and, when dynamic, the
/// ids vector's single extent even though neither is read as a MIR
/// `TensorExtent` value in the kernel body.
fn collect_gather_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement).is_none_or(|op| {
                !matches!(
                    op,
                    crate::MirCollectionOp::TensorGather
                        | crate::MirCollectionOp::TensorIndexedGather
                )
            }) {
                continue;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let [table, ids, ..] = call.args.as_slice() else {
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
                    .filter_map(|(axis, _)| {
                        u32::try_from(axis)
                            .ok()
                            .map(|axis| (table_local, None, axis))
                    }),
            );
            if matches!(ids_dims.first(), Some(crate::tensor_type::Dim::Runtime)) {
                reads.push((ids_local, None, 0));
            }
        }
    }
}

/// Routed recipes read the bank and ids axes directly from their input buffers.
fn collect_routed_runtime_reads(
    function: &MirFunction,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    use radix_types::routed_contraction::RoutedAxis;
    let Some((contract, origins)) = returned_routed_contract(function) else {
        return;
    };
    for (axis, (operand, dimension)) in
        contract
            .extents
            .iter()
            .zip([(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)])
    {
        if !matches!(axis, RoutedAxis::Literal(_)) {
            reads.push((origins[operand], None, dimension));
        }
    }
}

/// Recover a matmul operand's runtime axis resources. A resident transpose on
/// the right maps logical `[K, N]` axes onto physical `[N, K]` input axes.
fn matmul_runtime_operand_axes(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
    allow_transpose_view: bool,
) -> Option<(MirLocalId, Vec<u32>)> {
    let ty = crate::local_ty::operand_ty(function, operand)?;
    let dims = crate::tensor_type::tensor_dims(ty, validation).ok()?;
    let local_and_transposed = match operand {
        MirOperand::Place(place)
            if place.projections.is_empty() && matches!(place.base, MirPlaceBase::Local(_)) =>
        {
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            // A resident transposed view reads its source parameter out-major.
            match crate::resident_transpose::resident_transposes(function, validation)
                .into_iter()
                .find(|resident| resident.local == Some(local))
            {
                Some(resident) if allow_transpose_view => (resident.source, true),
                _ => (local, false),
            }
        }
        MirOperand::Temp(temp) if allow_transpose_view => {
            let source = function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    let MirStatementKind::RuntimeCall {
                        destination: Some(destination),
                        call:
                            crate::MirRuntimeCall {
                                intrinsic:
                                    crate::MirIntrinsic::Collection(
                                        crate::MirCollectionOp::TensorTranspose,
                                    ),
                                args,
                                ..
                            },
                        ..
                    } = &statement.kind
                    else {
                        return None;
                    };
                    if destination.base != MirPlaceBase::Temp(*temp)
                        || !destination.projections.is_empty()
                    {
                        return None;
                    }
                    let [MirOperand::Place(source)] = args.as_slice() else {
                        return None;
                    };
                    if !source.projections.is_empty() {
                        return None;
                    }
                    match source.base {
                        MirPlaceBase::Local(local) => Some(local),
                        MirPlaceBase::Temp(_) => None,
                    }
                })?;
            if dims.len() != 2 {
                return None;
            }
            (source, true)
        }
        MirOperand::Place(place)
            if allow_transpose_view
                && place.projections.is_empty()
                && matches!(place.base, MirPlaceBase::Temp(_)) =>
        {
            let MirPlaceBase::Temp(temp) = place.base else {
                return None;
            };
            return matmul_runtime_operand_axes(
                function,
                &MirOperand::Temp(temp),
                validation,
                allow_transpose_view,
            );
        }
        _ => return None,
    };
    let axes = dims
        .iter()
        .enumerate()
        .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
        .map(|(axis, _)| {
            let physical_axis = if local_and_transposed.1 {
                1 - axis
            } else {
                axis
            };
            u32::try_from(physical_axis).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    Some((local_and_transposed.0, axes))
}

/// Runtime axes of the two matmul operands. Literal axes need no resource.
fn matmul_runtime_axes(
    left: &[crate::tensor_type::Dim],
    right: &[crate::tensor_type::Dim],
) -> (Vec<u32>, Vec<u32>) {
    let runtime = |dims: &[crate::tensor_type::Dim]| {
        dims.iter()
            .enumerate()
            .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
            .filter_map(|(axis, _)| u32::try_from(axis).ok())
            .collect::<Vec<u32>>()
    };
    (runtime(left), runtime(right))
}

/// Collect softmax's dynamic input axes even without explicit MIR `TensorExtent` values.
///
/// Operands whose local/type/dimensions cannot be recovered are skipped; recipe admission must
/// diagnose unsupported shapes separately. The enclosing extent pass resolves parameter aliases.
fn collect_rowop_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
) {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement)
                != Some(crate::MirCollectionOp::TensorSoftmax)
            {
                continue;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let Some(operand) = call.args.first() else {
                continue;
            };
            let Some(local) = crate::read_analysis::operand_local(operand) else {
                continue;
            };
            let Some(ty) = crate::local_ty::operand_ty(function, operand) else {
                continue;
            };
            let Ok(dims) = crate::tensor_type::tensor_dims(ty, validation) else {
                continue;
            };
            reads.extend(
                dims.iter()
                    .enumerate()
                    .filter(|(_, dim)| matches!(dim, crate::tensor_type::Dim::Runtime))
                    .filter_map(|(axis, _)| {
                        u32::try_from(axis).ok().map(|axis| (local, None, axis))
                    }),
            );
        }
    }
}

/// Collect matmul's dynamic operand axes even without explicit MIR `TensorExtent` values.
///
/// Only two-argument calls with whole-local operands and recoverable tensor dimensions qualify.
/// Other forms are skipped here, not admitted; the recipe resolver owns their rejection.
fn collect_matmul_runtime_reads(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    reads: &mut Vec<(MirLocalId, Option<Symbol>, u32)>,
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
            let Some((left_local, left_axes)) =
                matmul_runtime_operand_axes(function, left, validation, false)
            else {
                continue;
            };
            let Some((right_local, right_axes)) =
                matmul_runtime_operand_axes(function, right, validation, true)
            else {
                continue;
            };
            reads.extend(left_axes.into_iter().map(|axis| (left_local, None, axis)));
            reads.extend(right_axes.into_iter().map(|axis| (right_local, None, axis)));
        }
    }
}

/// Append runtime matmul axes for left binding zero, then right binding one, in axis order.
///
/// The subchain caller must already have assigned those operand bindings. Literal axes need no
/// channel. Missing `u32` returns an error without rolling back earlier appends; existing channels
/// are not deduplicated. Whole-function synthesis collects the same axes through statement reads.
pub fn append_matmul_runtime_extent_resources(
    signature: &mut MirKernelSignature,
    left_dims: &[crate::tensor_type::Dim],
    right_dims: &[crate::tensor_type::Dim],
    right_transposed: bool,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let (left_axes, right_axes) = matmul_runtime_axes(left_dims, right_dims);
    for axis in left_axes {
        push_axis_extent_resource(signature, 0, axis, validation)?;
    }
    // A resident transposed right operand is bound as its rank-2 physical source.
    let mut right_axes: Vec<u32> = right_axes
        .into_iter()
        .map(|axis| if right_transposed { 1 - axis } else { axis })
        .collect();
    right_axes.sort_unstable();
    for axis in right_axes {
        push_axis_extent_resource(signature, 1, axis, validation)?;
    }
    Ok(())
}

/// Append tensor counts and a final fault record for dynamic checks not discharged by analysis.
///
/// Count channels cover distinct tensors with unproven direct indexes or reduction-helper reads.
/// Their order follows first occurrence in the index forms, then helper captures. Fault slots
/// cover tensor indexes, vector indexes, grouped reduction/scan keys, reduction-helper tensors,
/// constant throws, checked run-time sites (store traps, failable conversions, panics), and
/// decimal arithmetic, in that order; the site count must agree with reflection/emission.
/// Unrecognized throw discovery is treated as no throws. No discovered sites leaves the signature
/// unchanged. Missing `u32`/tensor bindings or an unrepresentable site count returns an ABI error.
///
/// This pass runs last: emitters and the host rely on the fault record following all data,
/// scratch, and extent bindings. A helper tensor may share an already-added tensor count channel
/// but still contributes its own fault slot.
fn append_fault_resources(
    function: &MirFunction,
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    let forms = super::unproven_indexes(function, validation);
    let vector_forms = super::unproven_vector_indexes(function, validation);
    let throws = super::throw_sites(function, &validation.types).map_or(0, |throws| throws.len());
    let group_axes = grid_reduce_node(function)
        .and_then(|(thread, _)| thread.group.as_ref())
        .map_or(0, |group| group.keys.len())
        + scan_node(function)
            .and_then(|(scan, _)| scan.group.as_ref())
            .map_or(0, |group| group.axes.len());
    let helper_tensors = grid_reduce_helper_tensors(function, validation);
    let checked = super::checked_sites(function, &validation.types).len();
    let d64 = usize::from(super::d64_fault_site(function, validation));
    if forms.is_empty()
        && vector_forms.is_empty()
        && group_axes == 0
        && throws == 0
        && checked == 0
        && d64 == 0
        && helper_tensors.is_empty()
    {
        return Ok(());
    }
    let word = validation
        .types
        .find_sized_numeric(Primitive::Int, NumericWidth::U32)
        .ok_or_else(|| MirAbiError::new(ERR_KERNEL_TENSOR_EXTENT_U32))?;
    let mut tensors: Vec<(MirLocalId, Option<Symbol>)> = Vec::new();
    for form in &forms {
        let key = (form.tensor, form.field);
        if !tensors.contains(&key) {
            tensors.push(key);
        }
    }
    for tensor in &helper_tensors {
        let key = (*tensor, None);
        if !tensors.contains(&key) {
            tensors.push(key);
        }
    }
    let mut next_binding = next_free_binding(signature);
    for (tensor, field) in tensors {
        let resource = signature
            .resources()
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(tensor)
                    && resource.source_field() == field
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
            class_origin: None,
        });
        next_binding += 1;
    }
    let sites = u32::try_from(
        forms.len()
            + vector_forms.len()
            + helper_tensors.len()
            + group_axes
            + throws
            + checked
            + d64,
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
        class_origin: None,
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
            class_origin: None,
        });
        next_binding += 1;
    }
    Ok((input_resources, next_binding))
}

/// The primary output resource of an indexed-view kernel: the `mut` tensor
/// parameter bound at its declared position.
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
        class_origin: None,
    }
}

impl MirKernelSignature {
    /// Derive a device-view/scalar kernel ABI without source names, using the default buffer limit.
    ///
    /// `function` must have coherent MIR types and locals in `validation`; this routine checks only
    /// the supported ABI subset, not full MIR validity or compute-stage eligibility. View admission
    /// requires device storage/locus. Host-owned tensor entry arguments require the separate
    /// `storage_buffer_kernel_with_interner_for_target_entry` constructor.
    ///
    /// Recognizes returned buffers/tuples, explicit indexed outputs, lane forms, and supported
    /// collectives. Positional index parameters use global invocation X. Declared parameter names
    /// are omitted; synthetic channels can still carry fixed names. The signature keeps the
    /// function's IDs and type handles, with launch defaults and required auxiliary channels. It
    /// performs no device allocation, execution, or diagnostics.
    ///
    /// # Errors
    ///
    /// Returns [`MirAbiError`] for unsupported entry shapes, matrix or inadmissible resource
    /// layouts, incompatible input/output types or counts, unresolved required extents/carriers,
    /// checked size or binding overflow, and storage-buffer count above
    /// [`DEFAULT_STORAGE_BUFFER_LIMIT`]. Only `StorageBuffer` resources count toward that limit,
    /// not extent, scratch, fault, or struct channels. A missing optional whole-dispatch `u32`
    /// carrier instead leaves that channel absent.
    ///
    /// # Panics
    ///
    /// Invalid type/index IDs can panic in arena lookup. The caller must supply matching tables
    /// and acyclic type aliases; ABI error handling does not repair corrupt companion state.
    pub fn storage_buffer_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_limit(function, validation, DEFAULT_STORAGE_BUFFER_LIMIT)
    }

    /// Derive an unnamed device-view/scalar ABI with a caller-selected storage-buffer capacity.
    ///
    /// Shares [`Self::storage_buffer_kernel`]'s input, output, and no-I/O contract. `limit` is an
    /// inclusive count policy, not a device query; it counts only resources of kind
    /// `StorageBuffer`. Other resource kinds and later mutations of the returned signature are not
    /// capacity-checked.
    ///
    /// # Errors
    ///
    /// Returns the ABI/layout/shape errors of [`Self::storage_buffer_kernel`], using `limit` rather
    /// than the default for capacity refusal. No partial signature is returned.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs can panic as described by [`Self::storage_buffer_kernel`].
    pub fn storage_buffer_kernel_with_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, None, false, limit)
    }

    /// Derive a named device-view/scalar ABI using the default storage-buffer limit.
    ///
    /// The interner must own `function`'s parameter symbols. The constructor copies available
    /// source names for reflection; parameter spellings do not affect form selection or builtin
    /// identity. Unnamed parameters still carry no source name. Other preconditions and result
    /// guarantees match [`Self::storage_buffer_kernel`].
    ///
    /// # Errors
    ///
    /// Returns the ABI/layout/shape/capacity errors of [`Self::storage_buffer_kernel`], plus
    /// invalid or repeated lane builtin requirements.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs or out-of-range symbols can panic during lookup.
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

    /// Derive a named device-view/scalar ABI with an explicit storage-buffer capacity.
    ///
    /// Shares [`Self::storage_buffer_kernel_with_interner`]'s symbol ownership and form-recognition
    /// contract. `limit` replaces the default inclusive count policy and counts only
    /// `StorageBuffer` resources, not every physical launch argument. No device capacity is
    /// queried.
    ///
    /// # Errors
    ///
    /// Returns the named constructor's ABI/layout/shape/builtin errors or a refusal under `limit`.
    /// No partial signature is returned.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs or out-of-range parameter symbols can panic during lookup.
    pub fn storage_buffer_kernel_with_interner_and_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, Some(interner), false, limit)
    }

    /// Derive a named target-entry ABI that also admits host-owned, host-locus tensor views.
    ///
    /// Uses [`DEFAULT_STORAGE_BUFFER_LIMIT`]. All other view requirements still apply, including
    /// contiguity, supported rank, and element layout. This opt-in only describes the entry
    /// boundary: it neither copies data to a device nor changes MIR types or ownership. The caller
    /// must arrange actual argument materialization. Symbol/table coherence and source-name
    /// reflection follow [`Self::storage_buffer_kernel_with_interner`].
    ///
    /// # Errors
    ///
    /// Returns the named constructor's errors, except that eligible host-owned views are admitted
    /// rather than refused for their storage/locus. Unsupported forms still fail without a
    /// signature.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs or out-of-range parameter symbols can panic during lookup.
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

    /// Derive a named, host-owned-view-capable target-entry ABI with an explicit buffer capacity.
    ///
    /// Shares [`Self::storage_buffer_kernel_with_interner_for_target_entry`]'s
    /// entry-materialization and companion-table obligations. `limit` replaces the default and
    /// counts only `StorageBuffer` resources. It does not check the total launch-argument count or
    /// query device capabilities.
    ///
    /// # Errors
    ///
    /// Returns target-entry ABI/layout/shape/builtin errors or a capacity refusal under `limit`.
    /// No partial signature is returned.
    ///
    /// # Panics
    ///
    /// Invalid arena IDs or out-of-range parameter symbols can panic during lookup.
    pub fn storage_buffer_kernel_with_interner_for_target_entry_and_limit(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: &Interner,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        Self::storage_buffer_kernel_with_names(function, validation, Some(interner), true, limit)
    }

    /// Coordinate form selection, auxiliary-resource ordering, and the final storage-buffer check.
    ///
    /// Specific in-place, tuple, scan, and grouped-reduction forms precede lane/positional
    /// fallback. The interner is used only to copy parameter source names for reflection; builtin
    /// form selection comes from MIR parameter modes. The host-owned view flag affects admission
    /// only. All mutation is on a fresh signature discarded on error.
    fn storage_buffer_kernel_with_names(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
        limit: StorageBufferLimitRecord,
    ) -> Result<Self, MirAbiError> {
        // Diagnose unsupported matrices before arity matching can obscure the actual cause.
        reject_kernel_matrix_abi(function, validation)?;
        reject_optional_result_outside_grid_reduction(function, validation)?;

        // In-place lane storage must remain one physical slot. Other structured result forms
        // precede generic buffers: in particular, tuples must be split into distinct output
        // resources rather than rejected as an aggregate by a single-output constructor.
        let shared_gemv = crate::shared_gemv::signature(
            function,
            validation,
            interner,
            allow_host_owned_tensor_entry,
        );
        let is_shared_gemv = shared_gemv.is_some();
        let signature = if let Some(signature) = shared_gemv {
            signature
        } else if let [field, lane] = function.params.as_slice()
            && is_lane_form(function)
            && field.mode == MirParamMode::MutRef
            && lane.mode == MirParamMode::Lane
            && crate::class_param::struct_def_of_type(field.ty, validation).is_none()
        {
            Self::in_place_lane_kernel(
                function,
                field,
                std::slice::from_ref(lane),
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )?
        } else if crate::device_copy_into::pointwise_class_copy(function).is_some() {
            Self::class_flattened_kernel(
                function,
                &function.params,
                &[],
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )?
        } else if !function.params.is_empty() && result_tuple_count(function, validation).is_some()
        {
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
        } else if let Some(signature) = Self::grid_reduce_return_kernel(
            function,
            validation,
            interner,
            allow_host_owned_tensor_entry,
        )? {
            signature
        } else if let Some(signature) = Self::source_named_indexed_view_kernel(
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
                interner,
                allow_host_owned_tensor_entry,
            )?
        };
        let mut signature = signature;
        // Collectives share scratch positions across stages. Axis channels follow that scratch,
        // and the fault record stays last so launch binding and site metadata agree.
        append_scan_scratch_resources(function, &mut signature, validation)?;
        append_partials_scratch_resource(function, &mut signature, validation)?;
        // An admitted shared-input GEMV resolves every extent concretely at
        // instantiation; never append runtime-extent bindings to its ABI.
        if !is_shared_gemv {
            append_tensor_extent_resources(function, &mut signature, validation)?;
        }
        append_fault_resources(function, &mut signature, validation)?;
        // Apply capacity to ordinary data buffers, not to every auxiliary launch argument.
        // Whole-function admission may fail while a consumer's decomposition can still succeed;
        // this routine returns the refusal rather than choosing a decomposition itself.
        let buffer_count = signature
            .resources()
            .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
            .count();
        if !limit.admits(buffer_count) {
            return Err(storage_buffer_limit_error(buffer_count, limit));
        }
        Ok(signature)
    }

    /// Recognize a scan before generic equal-element return-buffer admission.
    ///
    /// `Ok(None)` means no scan with a local source was found. A recognized scan requires a
    /// read-only source parameter, the same source/return shape and count, and a matching known
    /// rank; captures must also be read-only. Result elements may differ from source elements, as
    /// for count/all/any. Vacuum and lane parameters consume no buffer binding; struct captures use
    /// by-value resources.
    ///
    /// Empty and runtime source counts remain on resources but use a one-invocation dispatch
    /// placeholder. Scratch/axis/fault channels are added by the coordinator, not this recognizer.
    /// Invalid recognized forms return errors instead of falling through to another ABI.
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
        let class_uses = crate::class_param::collect_class_param_uses(function, validation);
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
            if let Some(use_info) = class_uses.get(&param.local) {
                require_valid_class_meta(param.ty, use_info.struct_def, validation)?;
                if !use_info.tensor_fields.is_empty() {
                    return Err(MirAbiError::new("device genus parameter: tensor field"));
                }
                if use_info.uniform_fields.is_empty() {
                    continue;
                }
                let genus = genus_uniform_layout(param.ty, &use_info.uniform_fields, validation)?;
                resources.push(MirKernelResource {
                    group: DEFAULT_KERNEL_RESOURCE_GROUP,
                    binding: u32::try_from(resources.len())
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    kind: MirKernelResourceKind::StructParam {
                        size_bytes: genus.size,
                    },
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty: param.ty,
                    element_count: 1,
                    source_local: Some(param.local),
                    source_name: param_source_name(param, interner),
                    reduced_projection: None,
                    class_origin: Some(MirClassResourceOrigin::UniformFields(
                        use_info.uniform_fields.clone(),
                    )),
                });
                continue;
            }
            if let Some(genus) = genus_param_layout(param.ty, validation)? {
                resources.push(MirKernelResource {
                    group: DEFAULT_KERNEL_RESOURCE_GROUP,
                    binding: u32::try_from(resources.len())
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    kind: MirKernelResourceKind::StructParam {
                        size_bytes: genus.size,
                    },
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty: param.ty,
                    element_count: 1,
                    source_local: Some(param.local),
                    source_name: param_source_name(param, interner),
                    reduced_projection: None,
                    class_origin: None,
                });
                continue;
            }
            let element_ty =
                buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?;
            let element_count = if param.local == source_local {
                source_element_count
            } else if Self::is_kernel_scalar_type(param.ty, validation)? {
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
                class_origin: None,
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
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs,
            called_builtins,
            workgroup: MirWorkgroupSize {
                x: crate::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP,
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

    /// Recognize a grid reduction returning its result: a literal bucket-shaped tensor for a
    /// grouped reduction, or one scalar for an ungrouped one.
    ///
    /// `Ok(None)` means no grid reduction, an ungrouped reduction that returns nothing (it stores
    /// its result through a `mut` parameter), or no direct tensor return type for a grouped one.
    /// Once recognized, a grouped return's dimensions must equal the declared bucket dimensions,
    /// and non-lane parameters must be nonempty and read-only. Inputs keep their independent
    /// counts; the fresh output has one cell per bucket (one cell for a scalar result) rather
    /// than obeying elementwise input/output count equality. Scratch and other auxiliary bindings
    /// are attached later. Shape/layout/count failures return errors.
    fn grid_reduce_return_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        let Some((thread, _)) = grid_reduce_node(function) else {
            return Ok(None);
        };
        let result_ty = validation.types.get(function.return_ty.semantic_id());
        if let Some(group) = thread.group.as_ref() {
            let Type::Tensor(_, result_shape) = result_ty else {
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
        } else if is_vacuum(function.return_ty, validation) || matches!(result_ty, Type::Tensor(..))
        {
            // An ungrouped reduction that returns nothing stores its result through a `mut`
            // parameter; a tensor result is no scalar reduction's. Optional scalar returns use
            // their non-null value layout, with presence derived from the source extent.
            return Ok(None);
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
        if (params.is_empty() && thread.virtual_domain.is_none())
            || params
                .iter()
                .any(|param| param.mode == MirParamMode::MutRef)
        {
            return Err(MirAbiError::new(
                "grid reduction return requires read-only input parameters",
            ));
        }
        // EDGE: the payload of an optional result comes from the result layout, the one place
        // that decides which scalars a kernel result may carry, rather than from a local
        // nullable unwrap. A payload the kernel ABI does not admit is refused there by name.
        let result_layout = if thread.group.is_none() {
            crate::abi::MirKernelResultLayout::for_grid_reduce(function, validation)?
        } else {
            None
        };
        let result_value_ty = result_layout.map_or(function.return_ty, |layout| layout.value_ty);
        let virtual_group_arg = thread.virtual_domain.is_some()
            && thread.group.is_some()
            && matches!(
                thread.op,
                crate::MirReduceOp::ArgMax | crate::MirReduceOp::ArgMin
            );
        let return_element_ty = if virtual_group_arg {
            let Type::Tensor(element, _) = result_ty else {
                return Ok(None);
            };
            let payload = validation
                .types
                .nullable_inner(*element)
                .unwrap_or(*element);
            buffer_element_type(
                MirType::semantic(payload),
                validation,
                allow_host_owned_tensor_entry,
            )?
        } else {
            buffer_element_type(result_value_ty, validation, allow_host_owned_tensor_entry)?
        };
        let return_element_count = match result_layout.map(|layout| layout.shape) {
            Some(crate::abi::MirKernelResultShape::Tuple { arity }) => u64::from(arity),
            _ if virtual_group_arg => thread
                .group
                .as_ref()
                .and_then(|group| {
                    group
                        .dimensions
                        .iter()
                        .try_fold(1u64, |n, dimension| n.checked_mul(*dimension))
                })
                .ok_or_else(|| MirAbiError::new("virtual grouped result size overflow"))?,
            _ => buffer_element_count(result_value_ty, validation)?,
        };
        let mut inputs = Vec::with_capacity(params.len());
        for (binding, param) in params.iter().enumerate() {
            let element_ty =
                buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?;
            let element_count = if matches!(
                validation.types.get(param.ty.semantic_id()),
                Type::Tensor(..)
            ) {
                // GridReduce input resources are read-only; literal empty sources are represented
                // by a zero count and handled by the empty-reduction dispatch path.
                crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                    param.ty, validation,
                )?
            } else {
                buffer_element_count(param.ty, validation)?
            };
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
                class_origin: None,
            });
        }
        let output_binding = u32::try_from(params.len())
            .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
        let output = MirKernelResource {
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
            class_origin: None,
        };
        let input = if let Some(input) = inputs.first() {
            input.clone()
        } else {
            // The signature's mandatory input slot aliases the actual output;
            // no source storage is introduced for a source-free domain.
            output.clone()
        };
        let extra_inputs = inputs.into_iter().skip(1).collect();
        Ok(Some(Self {
            function: function.id,
            input,
            extra_inputs,
            output,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs,
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize {
                x: crate::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP,
                y: 1,
                z: 1,
            },
            dispatch_size: MirKernelDispatchSize {
                x: result_layout.map_or(return_element_count, |_| 1),
                y: 1,
                z: 1,
            },
        }))
    }

    /// Try non-tuple forms after specialized collectives and lane-suffix recognition.
    ///
    /// Scalar-return reductions take precedence over generic scalar buffers. Output-parameter
    /// bodies are classified next as sequential or elementwise; remaining arities select returned
    /// buffers or positional `input*/output/index`. An unsupported shape returns an error, not a
    /// guessed ABI.
    fn fallback_kernel_signature(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        // An explicit output parameter is a distinct reduction ABI from a scalar return: it
        // already owns the result buffer that receives each workgroup's partial.
        if let Some(signature) = Self::reduction_output_parameter_kernel(
            function,
            validation,
            interner,
            allow_host_owned_tensor_entry,
        )? {
            return Ok(signature);
        }
        // A scalar reduction result is host-combined from per-workgroup partials, not a
        // one-cell elementwise output. Select that contract before generic returned buffers.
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
                    allow_empty_lane: false,
                    output_position: u32::try_from(output_position)
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    extra_output_positions: Vec::new(),
                },
            );
        }

        // A void non-lane body with several `mut` tensor outputs of one domain writes each
        // output at its declared position from the same dispatch: the first is the output and
        // the rest ride as `extra_outputs`, as for a lane-form kernel.
        if let Some((output_position, extra_positions)) =
            Self::same_domain_output_positions(function, validation)
        {
            return Self::single_lane_kernel(
                function,
                output_position,
                IndexedViewKernelContext {
                    validation,
                    builtin_inputs: Vec::new(),
                    interner,
                    allow_host_owned_tensor_entry,
                    allow_empty_lane: false,
                    output_position: u32::try_from(output_position)
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    extra_output_positions: extra_positions
                        .into_iter()
                        .map(|position| {
                            u32::try_from(position)
                                .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                },
            );
        }

        // A void body whose parameters are all read-only device views has no
        // output slot. It runs as one sequential kernel; the signature carries
        // the read inputs and a vacuous output alias that `resources()` omits.
        if Self::is_read_only_kernel_form(function, validation) {
            return Self::read_only_kernel(
                function,
                validation,
                interner,
                allow_host_owned_tensor_entry,
            );
        }

        // A void recipe-bearing kernel with one explicit `mut` tensor output and only
        // tensor/struct/non-`u32` scalar inputs has no positional invocation index. Route it
        // through the multi-input path without a builtin index so a trailing scalar data
        // argument (such as an `f32` scale) or trailing `mut` output is not refused by
        // `require_u32_index`, while applying the body's collection-op launch contract.
        // Bodies with a `u32` scalar parameter, zero `mut` outputs, or multiple `mut`
        // outputs keep the legacy positional `input*/output/index` rule.
        if body_has_recipe_op(function)
            && let Some(output_position) =
                Self::single_explicit_tensor_output_position(function, validation, false)
        {
            return Self::single_lane_kernel(
                function,
                output_position,
                IndexedViewKernelContext {
                    validation,
                    builtin_inputs: Vec::new(),
                    interner,
                    allow_host_owned_tensor_entry,
                    allow_empty_lane: false,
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
                    allow_empty_lane: false,
                    output_position: u32::try_from(inputs.len())
                        .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                    extra_output_positions: Vec::new(),
                };
                if let [input] = inputs
                    && genus_param_layout(input.ty, validation)?.is_none()
                    && !Self::is_kernel_scalar_type(input.ty, validation)?
                {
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

    /// Lane-mode parameters form the builtin suffix. `Ok(None)` means no applicable
    /// suffix/arity was found; a malformed lane suffix returns an error. With no mutable
    /// parameter, the last data parameter is the output; otherwise its declared position is
    /// retained. Several mutable outputs are allowed only for lane form; a void non-lane
    /// kernel whose further outputs share the first one's domain defers to the fallback, and
    /// every other shape is refused. A single mutable data tensor plus a lane suffix uses the
    /// in-place ABI. Lane builtins use `u32` layouts and distinct identities.
    ///
    /// A lone tensor input can use the one-input path; scalar/struct inputs and extra outputs
    /// require the multi-input path so count-one resources are not mistaken for tensor device
    /// views.
    fn source_named_indexed_view_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        let params = function.params.as_slice();
        if params.len() < 2 {
            return Ok(None);
        }

        let mut builtin_start = params.len();
        while builtin_start > 0 && params[builtin_start - 1].mode == MirParamMode::Lane {
            builtin_start -= 1;
        }
        if builtin_start == params.len() {
            return Ok(None);
        }
        let declared = &params[..builtin_start];
        let has_class_param = declared
            .iter()
            .any(|param| crate::class_param::struct_def_of_type(param.ty, validation).is_some());
        if is_lane_form(function) && has_class_param {
            return Self::class_flattened_kernel(
                function,
                declared,
                &params[builtin_start..],
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )
            .map(Some);
        }
        if is_lane_form(function)
            && let [field] = declared
            && field.mode == MirParamMode::MutRef
        {
            return Self::in_place_lane_kernel(
                function,
                field,
                &params[builtin_start..],
                validation,
                interner,
                allow_host_owned_tensor_entry,
            )
            .map(Some);
        }
        if params.len() < 3 {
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
        let mut_positions: Vec<usize> = declared
            .iter()
            .enumerate()
            .filter(|(_, param)| param.mode == MirParamMode::MutRef)
            .map(|(position, _)| position)
            .collect();
        // A lane-form kernel may declare several `mut` outputs: the first is
        // the output and the rest are `extra_outputs`, each written at its own
        // lane coordinates. A void non-lane kernel whose further `mut` outputs
        // share the first one's domain is bound by the fallback's single-output
        // form instead; here its last output would be mistaken for the index.
        // Any other shape keeps the one-output rule.
        let (output_position, extra_positions): (usize, Vec<usize>) = match mut_positions.as_slice()
        {
            [] => (declared.len() - 1, Vec::new()),
            [position] => (*position, Vec::new()),
            [first, rest @ ..] if is_lane_form(function) => (*first, rest.to_vec()),
            [first, rest @ ..]
                if !body_reads_mut_output(function)
                    && rest.iter().all(|&position| {
                        same_output_domain(&declared[*first], &declared[position], validation)
                    }) =>
            {
                return Ok(None);
            }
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
        let builtin_inputs = builtin_inputs_for_lane_params(builtin_params, validation, interner)?;
        let context = IndexedViewKernelContext {
            validation,
            builtin_inputs,
            interner,
            allow_host_owned_tensor_entry,
            allow_empty_lane: is_lane_form(function),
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
                    && !Self::is_kernel_scalar_type(input.ty, validation)?
                    && !(is_lane_form(function)
                        && single_lane_vector_param(input.ty, validation)) =>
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

    /// Build a lane-form or pointwise kernel ABI with flattened nominal class parameters.
    ///
    /// Live `tensor` fields become individual `StorageBuffer` resources (`Read` for `let` fields
    /// or non-`MutRef` params; `ReadWrite` for `mut` fields under a `MutRef` param), live
    /// scalar/vector fields pack into one `GenusParam` uniform resource per class parameter, and
    /// unreferenced fields are omitted completely.
    fn class_flattened_kernel(
        function: &MirFunction,
        declared: &[MirParam],
        builtin_params: &[MirParam],
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        if !is_vacuum(function.return_ty, validation) {
            return Err(MirAbiError::new(ERR_INDEXED_VIEW_RETURNS_VACUUM));
        }
        let builtin_inputs = builtin_inputs_for_lane_params(builtin_params, validation, interner)?;
        let class_uses = crate::class_param::collect_class_param_uses(function, validation);
        let has_mut_non_class = declared.iter().any(|param| {
            crate::class_param::struct_def_of_type(param.ty, validation).is_none()
                && param.mode == MirParamMode::MutRef
        });
        let has_effective_class_write = declared.iter().any(|param| {
            class_uses.get(&param.local).is_some_and(|use_info| {
                use_info
                    .tensor_fields
                    .iter()
                    .any(|tf| tf.writable && tf.written_in_body)
            })
        });
        let legacy_last_output = !has_mut_non_class
            && !has_effective_class_write
            && declared.len() >= 2
            && declared.last().is_some_and(|param| {
                crate::class_param::struct_def_of_type(param.ty, validation).is_none()
            });

        let mut next_binding = 0u32;
        let mut alloc_binding = || -> Result<u32, MirAbiError> {
            let binding = next_binding;
            next_binding = next_binding
                .checked_add(1)
                .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
            Ok(binding)
        };

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for (position, param) in declared.iter().enumerate() {
            if let Some(use_info) = class_uses.get(&param.local) {
                require_valid_class_meta(param.ty, use_info.struct_def, validation)?;
                for tf in &use_info.tensor_fields {
                    let element_ty =
                        device_view_element_type(tf.ty, validation, allow_host_owned_tensor_entry)?;
                    let element_count = if is_lane_form(function) {
                        crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                            tf.ty, validation,
                        )?
                    } else {
                        device_view_element_count_or_runtime(tf.ty, validation)?
                    };
                    let binding = alloc_binding()?;
                    let effective_write = tf.writable && tf.written_in_body;
                    let (role, access) = if effective_write {
                        (
                            MirKernelResourceRole::Output,
                            MirKernelResourceAccess::ReadWrite,
                        )
                    } else {
                        (MirKernelResourceRole::Input, MirKernelResourceAccess::Read)
                    };
                    let resource = MirKernelResource {
                        group: DEFAULT_KERNEL_RESOURCE_GROUP,
                        binding,
                        kind: MirKernelResourceKind::StorageBuffer,
                        role,
                        access,
                        element_ty,
                        element_count,
                        source_local: Some(param.local),
                        source_name: param_source_name(param, interner),
                        reduced_projection: None,
                        class_origin: Some(MirClassResourceOrigin::TensorField(tf.field)),
                    };
                    if effective_write {
                        outputs.push(resource);
                    } else {
                        inputs.push(resource);
                    }
                }
                if !use_info.uniform_fields.is_empty() {
                    let layout =
                        genus_uniform_layout(param.ty, &use_info.uniform_fields, validation)?;
                    let binding = alloc_binding()?;
                    inputs.push(MirKernelResource {
                        group: DEFAULT_KERNEL_RESOURCE_GROUP,
                        binding,
                        kind: MirKernelResourceKind::StructParam {
                            size_bytes: layout.size,
                        },
                        role: MirKernelResourceRole::Input,
                        access: MirKernelResourceAccess::Read,
                        element_ty: param.ty,
                        element_count: 1,
                        source_local: Some(param.local),
                        source_name: param_source_name(param, interner),
                        reduced_projection: None,
                        class_origin: Some(MirClassResourceOrigin::UniformFields(
                            use_info.uniform_fields.clone(),
                        )),
                    });
                }
                continue;
            }

            let is_output = param.mode == MirParamMode::MutRef
                || (legacy_last_output && position + 1 == declared.len());
            let binding = alloc_binding()?;
            if is_output {
                let element_ty =
                    device_view_element_type(param.ty, validation, allow_host_owned_tensor_entry)?;
                let element_count = if is_lane_form(function) {
                    crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                        param.ty, validation,
                    )?
                } else {
                    device_view_element_count_or_runtime(param.ty, validation)?
                };
                outputs.push(indexed_view_output_resource(
                    param,
                    binding,
                    element_ty,
                    element_count,
                    interner,
                ));
            } else {
                let (element_ty, element_count) = if is_lane_form(function)
                    && single_lane_vector_param(param.ty, validation)
                {
                    (param.ty, 1)
                } else if Self::is_kernel_scalar_type(param.ty, validation)? {
                    (
                        buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)?,
                        buffer_element_count(param.ty, validation)?,
                    )
                } else {
                    (
                        device_view_element_type(
                            param.ty,
                            validation,
                            allow_host_owned_tensor_entry,
                        )?,
                        if is_lane_form(function) {
                            crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                                param.ty, validation,
                            )?
                        } else {
                            device_view_element_count_or_runtime(param.ty, validation)?
                        },
                    )
                };
                inputs.push(MirKernelResource {
                    group: DEFAULT_KERNEL_RESOURCE_GROUP,
                    binding,
                    kind: MirKernelResourceKind::StorageBuffer,
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty,
                    element_count,
                    source_local: Some(param.local),
                    source_name: param_source_name(param, interner),
                    reduced_projection: None,
                    class_origin: None,
                });
            }
        }

        if outputs.is_empty() {
            return Err(MirAbiError::new(
                "indexed view kernel requires a mutable output parameter or mutable tensor field",
            ));
        }
        let mut outputs_iter = outputs.into_iter();
        let mut output = outputs_iter
            .next()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_outputs: Vec<_> = outputs_iter.collect();

        let mut inputs_iter = inputs.into_iter();
        let input = match inputs_iter.next() {
            Some(input) => input,
            None => {
                if kernel_has_collection_op(function, |_| true)
                    || grid_reduce_node(function).is_some()
                    || scan_node(function).is_some()
                {
                    return Err(MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT));
                }
                output.access = MirKernelResourceAccess::ReadWrite;
                MirKernelResource {
                    role: MirKernelResourceRole::Input,
                    ..output.clone()
                }
            }
        };
        let extra_inputs: Vec<_> = inputs_iter.collect();

        let mut dispatch_count = output.element_count;
        for extra in &extra_outputs {
            if dispatch_count == super::RUNTIME_SHAPED_ELEMENT_COUNT
                || (extra.element_count != super::RUNTIME_SHAPED_ELEMENT_COUNT
                    && extra.element_count > dispatch_count)
            {
                dispatch_count = extra.element_count;
            }
        }

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output,
            extra_outputs,
            accumulation_buffers: Vec::new(),
            builtin_inputs,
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
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Split a nonempty returned tuple of tensor device views into distinct output buffers.
    ///
    /// Every non-vacuum parameter becomes a read input; at least one such resource is required.
    /// Outputs follow the inputs in tuple order and retain independent types/counts. No aggregate
    /// resource represents the tuple. Recoverable return-field locals become output provenance for
    /// cross-kernel producer/consumer joins; unavailable provenance remains `None`.
    ///
    /// Dispatch covers the maximum output extent, with per-output bounds handled by consumers.
    /// Unsupported tuple elements, absent inputs, and checked binding overflow return ABI errors.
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

        // Vacuum residuals from differentiation carry no storage. Compact the input bindings
        // before allocating outputs, so every tuple field gets its own slot after real inputs.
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

        // Decomposed subchains share the source local table. Preserve field locals so the
        // device program can join producer outputs to consumer inputs for the same value;
        // separate invented identities would leave intermediate buffers uninitialized.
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
                class_origin: None,
            });
        }
        let output = outputs.remove(0);
        let extra_outputs = outputs;
        // A first-output-only dispatch leaves larger outputs incomplete. Cover the union;
        // kernel plans retain each output's own write bound for smaller buffers.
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

    /// Recover field-local provenance from a single-block returned tuple construction.
    ///
    /// Accepts local-place or temporary returns whose base matches an ordered tuple `Construct`.
    /// Every item must be a non-spread whole-local place. Returns locals in tuple order, or `None`
    /// when the shape cannot be recovered; callers then omit provenance rather than invent
    /// identities. This pattern query relies on validated destination/projection consistency, not
    /// dataflow analysis.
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

    /// Recognize a reduction kernel whose per-workgroup partials are written to a declared
    /// mutable tensor parameter.
    ///
    /// The reduction contract supplies the workgroup width, input extent, and partial count;
    /// the mutable parameter supplies the existing output binding. This form is restricted to a
    /// vacuum-return, non-lane kernel with exactly one mutable tensor output and at least one
    /// read-only tensor input. The reduction's source must resolve to one of those inputs, and
    /// its element type must match the output. `Ok(None)` means the function is not this form;
    /// malformed recognized tensor views retain their ordinary ABI errors.
    fn reduction_output_parameter_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Option<Self>, MirAbiError> {
        if is_lane_form(function) || !is_vacuum(function.return_ty, validation) {
            return Ok(None);
        }
        let Some(CollectionOpContract::Reduction {
            length,
            workgroup_x,
            partials,
        }) = collection_op_contract(function, validation)?
        else {
            return Ok(None);
        };
        let Some((output_position, output)) = function
            .params
            .iter()
            .enumerate()
            .find(|(_, param)| param.mode == MirParamMode::MutRef)
        else {
            return Ok(None);
        };
        if output_position + 1 != function.params.len()
            || function
                .params
                .iter()
                .filter(|param| param.mode == MirParamMode::MutRef)
                .count()
                != 1
            || !matches!(
                validation.types.get(output.ty.semantic_id()),
                Type::Tensor(..)
            )
        {
            return Ok(None);
        }
        let inputs: Vec<_> = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::MutRef)
            .collect();
        if inputs.is_empty()
            || inputs.iter().any(|param| {
                !matches!(
                    validation.types.get(param.ty.semantic_id()),
                    Type::Tensor(..)
                )
            })
        {
            return Ok(None);
        }
        let reduction_source = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    return None;
                };
                if !matches!(
                    &call.intrinsic,
                    MirIntrinsic::Collection(
                        MirCollectionOp::Sum
                            | MirCollectionOp::TensorMean
                            | MirCollectionOp::TensorMax
                            | MirCollectionOp::TensorMin
                    )
                ) {
                    return None;
                }
                call.args
                    .first()
                    .and_then(crate::read_analysis::operand_local)
                    .map(|local| ParameterAliases::new(function).resolve(local))
            });
        let Some(source) = reduction_source else {
            return Ok(None);
        };
        let Some(source_param) = inputs.iter().find(|param| param.local == source) else {
            return Ok(None);
        };

        let mut resources = Vec::with_capacity(inputs.len());
        for (position, param) in function.params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef {
                continue;
            }
            resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(position)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: device_view_element_type(
                    param.ty,
                    validation,
                    allow_host_owned_tensor_entry,
                )?,
                element_count: device_view_element_count(param.ty, validation)?,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
                class_origin: None,
            });
        }
        let mut resources = resources.into_iter();
        let input = resources
            .next()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs: Vec<_> = resources.collect();
        let source_element_ty =
            device_view_element_type(source_param.ty, validation, allow_host_owned_tensor_entry)?;
        let output_element_ty =
            device_view_element_type(output.ty, validation, allow_host_owned_tensor_entry)?;
        require_same_element_type(source_element_ty, output_element_ty, validation)?;
        let output_element_count = device_view_element_count(output.ty, validation)?;
        if output_element_count != RUNTIME_SHAPED_ELEMENT_COUNT && output_element_count < partials {
            return Err(MirAbiError::new(
                "reduction output tensor cannot hold one partial per workgroup",
            ));
        }
        let output_resource = indexed_view_output_resource(
            output,
            u32::try_from(output_position)
                .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
            output_element_ty,
            output_element_count,
            interner,
        );
        let signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output: output_resource,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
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
        let mut signature = signature;
        apply_collection_op_contract(function, &mut signature, validation)?;
        debug_assert_eq!(signature.output.element_count, partials);
        Ok(Some(signature))
    }

    /// Recognize a non-lane scalar-return reduction whose device output is workgroup partials.
    ///
    /// `Ok(None)` means lane form, no reduction contract, or a non-scalar/unavailable return
    /// layout. Every non-vacuum input must be an admitted tensor device view. The output uses the
    /// first input's element type and the contract's partial count; the scalar result is combined
    /// by the host rather than written as a single device cell. Launch geometry comes from the
    /// contract. Missing inputs or inadmissible views/counts return errors once this form is
    /// selected.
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
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            // Put global X first because the grid-stride loop needs a global starting index.
            // Emitters may add local/workgroup dependencies for the tree and partial writes.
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

    /// Build binding-zero input and binding-one returned output for a one-parameter kernel.
    ///
    /// Vector parameters are one packed cell and bypass tensor element/count equality. Other inputs
    /// must match the output element type; tensor returns also require equal flat counts. Without a
    /// collection operation or scalar/vector exception, semantic parameter/return types must match.
    /// A scalar return may consume a larger input. Resolved collection launch contracts replace the
    /// generic one-dimensional defaults after resource construction; failures discard the
    /// signature.
    fn return_buffer_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        param: &MirParam,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        let vector = vector_param_layout(param.ty, validation)?;
        let scalar_return = Self::is_kernel_scalar_type(function.return_ty, validation)?;
        // A scalar result owns a one-element output and one invocation, just
        // as in the multi-input arm. A by-value vector also owns its input
        // extent independently of the return.
        let shaped_conversion = match function.blocks.as_slice() {
            [block] => match (block.statements.as_slice(), &block.terminator.kind) {
                ([statement], MirTerminatorKind::Return(Some(MirOperand::Place(result)))) => {
                    if let MirStatementKind::RuntimeCall {
                        destination: Some(destination),
                        call,
                    } = &statement.kind
                        && destination == result
                        && let MirIntrinsic::Convert(conversion) = &call.intrinsic
                    {
                        let types = validation.types.as_table();
                        conversion.flavor == crate::MirConversionFlavor::Shaped
                            && conversion.source_ty == param.ty
                            && conversion.target_ty == function.return_ty
                            && call.return_ty == function.return_ty
                            && call.args.len() == 1
                            && matches!(&call.args[0], MirOperand::Place(place)
                                if place.base == MirPlaceBase::Local(param.local) && place.projections.is_empty())
                            && matches!(
                                (radix_types::shaped_conversion::parts(types, param.ty.semantic_id()),
                                 radix_types::shaped_conversion::parts(types, function.return_ty.semantic_id())),
                                (Some((radix_types::shaped_conversion::ShapedFamily::Tensor, _, a)),
                                 Some((radix_types::shaped_conversion::ShapedFamily::Tensor, _, b)))
                                    if radix_types::shaped_conversion::same_shape(types, a, b)
                            )
                    } else {
                        false
                    }
                }
                _ => false,
            },
            _ => false,
        };
        if vector.is_none()
            && !scalar_return
            && !shaped_conversion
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
            if !shaped_conversion {
                require_same_element_type(param_element_ty, return_element_ty, validation)?;
            }
            // Tensor returns retain the multi-input arm's flat element-count
            // equality law. A rectangular transpose preserves that count;
            // only a scalar return may use a one-element output for a larger
            // input buffer.
            if !scalar_return
                && param_element_count != return_element_count
                && !super::expanded_return::is_proven_expanded_return_kernel(function, validation)
            {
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
                // A scalar return is separate from the parameter resources. Preserve a mutable
                // parameter as in-place state instead of silently downgrading it to read-only.
                access: if param.mode == MirParamMode::MutRef {
                    MirKernelResourceAccess::ReadWrite
                } else {
                    MirKernelResourceAccess::Read
                },
                element_ty: param_element_ty,
                element_count: param_element_count,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
                class_origin: None,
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
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(return_element_count),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        // Equal flat counts do not imply elementwise geometry: a rectangular transpose keeps
        // its cell count while still needing the collection's workgroup and dispatch contract.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Bind declared inputs consecutively, followed by a fresh returned-output buffer.
    ///
    /// Vectors and scalars are count-one inputs independent of tensor extents. Tensor inputs must
    /// match the return element type and, for a non-scalar return, its flat element count, except
    /// for an isolated returned routed contraction with its own typed input contract. A scalar
    /// return owns a one-cell output even when tensor inputs are larger. Optional runtime count and
    /// collection launch contracts refine the generic defaults; layout/count/binding failures
    /// return errors rather than an approximate ABI.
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
        let routed_return = returned_routed_contract(function).is_some();
        let return_element_count = if routed_return {
            device_view_element_count_or_runtime(function.return_ty, validation)?
        } else {
            buffer_element_count(function.return_ty, validation)?
        };

        let scalar_return = Self::is_kernel_scalar_type(function.return_ty, validation)?;
        // Routed contraction has independently shaped float and integer inputs;
        // it is not an elementwise return-buffer kernel. Limit this exception
        // to inputs and a result matching its contract. The device recipe separately
        // verifies the operand forwarding chain and rejects fused bodies.
        let routed = returned_routed_contract(function).is_some_and(|(contract, _)| {
            (3..=4).contains(&inputs.len())
                && validation
                    .types
                    .equals(function.return_ty.semantic_id(), contract.result)
                && inputs.iter().all(|input| {
                    contract
                        .argument_types()
                        .any(|ty| validation.types.equals(input.ty.semantic_id(), ty))
                })
                && contract.argument_types().all(|ty| {
                    inputs
                        .iter()
                        .any(|input| validation.types.equals(input.ty.semantic_id(), ty))
                })
        });
        let mut input_resources = Vec::with_capacity(inputs.len());
        let mut expanded_return_proven: Option<bool> = None;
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
                    if routed {
                        device_view_element_count_or_runtime(input.ty, validation)?
                    } else {
                        buffer_element_count(input.ty, validation)?
                    },
                )
            };
            // A scalar result is written by the single invocation dispatched
            // for its one-element output; tensor results retain the
            // elementwise input/output count equality law unless routed.
            if !routed && vector.is_none() && !Self::is_kernel_scalar_type(input.ty, validation)? {
                require_same_element_type(input_element_ty, return_element_ty, validation)?;
                if !scalar_return && input_element_count != return_element_count {
                    let proven = *expanded_return_proven.get_or_insert_with(|| {
                        super::expanded_return::is_proven_expanded_return_kernel(
                            function, validation,
                        )
                    });
                    if !proven {
                        return Err(MirAbiError::new(ERR_KERNEL_IO_ELEMENT_MISMATCH));
                    }
                }
            }
            input_resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(binding)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                // Input position does not imply read-only access: mut-ref parameters retain
                // their state writes even when the function also returns a scalar.
                access: if input.mode == MirParamMode::MutRef {
                    MirKernelResourceAccess::ReadWrite
                } else {
                    MirKernelResourceAccess::Read
                },
                element_ty: input_element_ty,
                element_count: input_element_count,
                source_local: Some(input.local),
                source_name: param_source_name(input, interner),
                reduced_projection: None,
                class_origin: None,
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
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(return_element_count),
        };
        maybe_append_runtime_extent(function, &mut signature, validation);
        // Collection geometry is a property of the body, not of the input arity that selected
        // this constructor. Keep it identical to the one-input and indexed-view paths.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Recognize a count-one kernel scalar, excluding the default `float` representation.
    ///
    /// Layout lookup failure returns an ABI error; a resolved non-scalar or unsupported scalar
    /// yields `false`. This does not admit tensor device views or packed vector parameters.
    fn is_kernel_scalar_type(
        ty: MirType,
        validation: &MirValidationContext<'_>,
    ) -> Result<bool, MirAbiError> {
        let layout = validation
            .layouts
            .layout_for_type(ty)
            .map_err(|error| MirAbiError::new(error.message))?;
        Ok(!crate::tensor_type::is_default_float_type(ty, validation)
            && matches!(
                layout.kind,
                MirLayoutKind::Scalar(scalar)
                    if crate::tensor_type::is_kernel_element_layout(scalar)
            ))
    }

    /// The one-resource ABI for a mut-only `LaneGrid` function: the same
    /// caller-owned tensor supplies the lane domain and receives each lane's
    /// write. The input/output fields alias one binding with read-write access;
    /// `resources()` exposes that physical storage slot once.
    fn in_place_lane_kernel(
        function: &MirFunction,
        field: &MirParam,
        builtin_params: &[MirParam],
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        if !is_vacuum(function.return_ty, validation) {
            return Err(MirAbiError::new(ERR_INDEXED_VIEW_RETURNS_VACUUM));
        }
        if field.mode != MirParamMode::MutRef || !is_lane_form(function) {
            return Err(MirAbiError::new(
                "in-place lane ABI requires one mut tensor and a lane parameter",
            ));
        }
        if kernel_has_collection_op(function, |_| true)
            || grid_reduce_node(function).is_some()
            || scan_node(function).is_some()
        {
            return Err(MirAbiError::new(
                "in-place lane ABI does not admit a collection recipe",
            ));
        }
        let element_ty =
            device_view_element_type(field.ty, validation, allow_host_owned_tensor_entry)?;
        let element_count = crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
            field.ty, validation,
        )?;
        let resource = MirKernelResource {
            group: DEFAULT_KERNEL_RESOURCE_GROUP,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::ReadWrite,
            element_ty,
            element_count,
            source_local: Some(field.local),
            source_name: param_source_name(field, interner),
            reduced_projection: None,
            class_origin: None,
        };
        let output = MirKernelResource {
            role: MirKernelResourceRole::Output,
            ..resource.clone()
        };
        Ok(Self {
            function: function.id,
            input: resource,
            extra_inputs: Vec::new(),
            output,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: builtin_inputs_for_lane_params(builtin_params, validation, interner)?,
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: dispatch_size_for_1d_elements(
                if element_count == super::RUNTIME_SHAPED_ELEMENT_COUNT {
                    1
                } else {
                    element_count
                },
            ),
        })
    }

    /// Build one read tensor, one mutable-output tensor, and an explicit invocation index.
    ///
    /// Requires vacuum return and a `u32` index layout. Input/output element compatibility is
    /// enforced except for lane form; the first matmul input may use the BF16-to-F32 exception.
    /// Flat counts are independent, and runtime output count uses a dispatch placeholder of one.
    /// Binding positions and builtin classification come from `context`; collection contracts can
    /// replace launch defaults.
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
        let count_for = |ty| {
            if context.allow_empty_lane
                || kernel_has_collection_op(function, |op| {
                    matches!(
                        op,
                        MirCollectionOp::TensorMatMul
                            | MirCollectionOp::TensorQuantizedMatMul
                            | MirCollectionOp::TensorTranspose
                            | MirCollectionOp::TensorScatterAdd
                            | MirCollectionOp::TensorLogSumExp
                            | MirCollectionOp::TensorLogSumExpVjp
                            | MirCollectionOp::TensorLayerNorm
                            | MirCollectionOp::TensorRmsNorm
                    )
                })
            {
                crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                    ty, validation,
                )
            } else {
                device_view_element_count_or_runtime(ty, validation)
            }
        };
        let input_element_count = count_for(input.ty)?;
        let output_element_count = count_for(output.ty)?;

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
                class_origin: None,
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
        // Indexed tensor shapes alone cannot determine a reduction or matmul launch; use the
        // body's resolved collection contract rather than the generic output-length default.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }

    /// Build indexed/lane or implicit output-parameter storage with independent input resources.
    ///
    /// Requires vacuum return and validates an explicit index, when supplied, as `u32`. `None`
    /// selects either a per-element output body or a sequential single-invocation body,
    /// distinguished by MIR statement shape. Lane/sequential inputs need no shared output element
    /// type; scalar/struct resources are count-one. Extra mutable outputs retain declaration
    /// positions and the static dispatch covers the largest known output count. Collection
    /// contracts refine non-sequential launches. Invalid views, incompatible elements, missing
    /// inputs, or binding failures return errors.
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
        let explicit_output_recipe = index.is_none() && body_has_recipe_op(function);
        // An elementwise output-parameter kernel has no index parameter either,
        // but it is not a single lane: it runs per element.
        let elementwise_output = index.is_none() && body_has_tensor_elementwise(function);
        let per_lane = (index.is_none() && !elementwise_output && !explicit_output_recipe)
            || is_lane_form(function);

        // Whole-tensor elementwise entries and carried lane-domain entries are
        // guarded by call-site geometry: an empty domain launches no invocations.
        // Direct indexed-view construction remains strict without that guarantee.
        let empty_counts = (elementwise_output && !is_lane_form(function))
            || context.allow_empty_lane
            || kernel_has_collection_op(function, |op| {
                matches!(
                    op,
                    MirCollectionOp::TensorMatMul
                        | MirCollectionOp::TensorQuantizedMatMul
                        | MirCollectionOp::TensorTranspose
                        | MirCollectionOp::TensorScatterAdd
                        | MirCollectionOp::TensorLogSumExp
                        | MirCollectionOp::TensorLogSumExpVjp
                        | MirCollectionOp::TensorLayerNorm
                        | MirCollectionOp::TensorRmsNorm
                )
            });
        let count_for = |ty: MirType| {
            if empty_counts {
                crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                    ty, validation,
                )
            } else {
                device_view_element_count_or_runtime(ty, validation)
            }
        };

        let output_element_ty =
            device_view_element_type(output.ty, validation, context.allow_host_owned_tensor_entry)?;
        let output_element_count = count_for(output.ty)?;
        let input_resources = Self::multi_input_resources(
            inputs,
            function,
            validation,
            per_lane,
            empty_counts,
            output_element_ty,
            &context,
        )?;

        let mut output_resource = indexed_view_output_resource(
            output,
            context.output_position,
            output_element_ty,
            output_element_count,
            context.interner,
        );
        let mut input_resources = input_resources.into_iter();
        let input = match input_resources.next() {
            Some(input) => input,
            // A lane-form kernel whose tensors are all `mut` outputs
            // (`fill(mut a, mut b)`) has no read-only input. Its first output
            // supplies the lane domain, as in the one-`mut` in-place form, so
            // the input and output fields alias one read-write binding and
            // `resources()` binds it once.
            None if is_lane_form(function)
                && !kernel_has_collection_op(function, |_| true)
                && grid_reduce_node(function).is_none()
                && scan_node(function).is_none() =>
            {
                output_resource.access = MirKernelResourceAccess::ReadWrite;
                MirKernelResource {
                    role: MirKernelResourceRole::Input,
                    ..output_resource.clone()
                }
            }
            None => return Err(MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT)),
        };
        let extra_inputs = input_resources.collect();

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
            let element_count = count_for(extra.ty)?;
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
                class_origin: None,
            });
        }

        let mut signature = Self {
            function: function.id,
            input,
            extra_inputs,
            output: output_resource,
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
        if index.is_none() && !elementwise_output && !explicit_output_recipe {
            // Single lane: one thread runs the whole body. No recipe contract
            // applies; the body's collection-op statements are scalar math.
            signature.dispatch_size = MirKernelDispatchSize { x: 1, y: 1, z: 1 };
            return Ok(signature);
        }
        // Indexed tensor shapes alone cannot determine a reduction or matmul launch; use the
        // body's resolved collection contract rather than the generic output-length default.
        apply_collection_op_contract(function, &mut signature, validation)?;
        Ok(signature)
    }
    /// Map inputs to declared slots while skipping every output position in `context`.
    ///
    /// Direct struct parameters become count-one by-value resources; scalars become count-one
    /// buffer resources. Tensor views keep their own counts; with `allow_empty_counts` a literal
    /// zero extent is a zero count rather than a refusal. Unless `per_lane` or a recognized
    /// gather-IDs input applies, check element compatibility with the output, permitting BF16 only
    /// for the first matmul input. Layout/admission/compatibility/binding errors return no partial
    /// resource vector.
    fn multi_input_resources(
        inputs: &[MirParam],
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        per_lane: bool,
        allow_empty_counts: bool,
        output_element_ty: MirType,
        context: &IndexedViewKernelContext<'_>,
    ) -> Result<Vec<MirKernelResource>, MirAbiError> {
        let mut input_resources = Vec::new();
        for (binding, input) in inputs.iter().enumerate() {
            let genus = genus_param_layout(input.ty, validation)?;
            let (input_element_ty, input_element_count) = if per_lane
                // Lane and sequential kernels both receive vectors by value.
                && single_lane_vector_param(input.ty, validation)
            {
                (input.ty, 1)
            } else if genus.is_some() {
                // A by-value struct is one packed value, not a tensor cell stream. Its
                // separately resolved layout travels with the artifact, so tensor compatibility
                // must not compare its aggregate type with the output's element type.
                (input.ty, 1)
            } else if Self::is_kernel_scalar_type(input.ty, validation)? {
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
                // Empty counts are admitted only where call-site geometry guards the launch.
                let input_element_count = if allow_empty_counts {
                    crate::abi::resource::device_view_element_count_allow_empty_or_runtime(
                        input.ty, validation,
                    )?
                } else {
                    device_view_element_count_or_runtime(input.ty, validation)?
                };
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
                    MirKernelResourceKind::StructParam {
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
                class_origin: None,
            });
        }
        Ok(input_resources)
    }

    /// Classify a vacuum-return output-parameter body that needs one sequential invocation.
    ///
    /// Requires at least two parameters, no lane-mode parameter, exactly one mutable direct tensor
    /// output, and no collection recipe. Every parameter must be a direct tensor, an admitted
    /// struct, or an admitted scalar whose layout is not `u32`; excluding scalar `u32` avoids
    /// confusing a positional invocation index with data. The body must not carry the elementwise
    /// statement shapes recognized by `is_elementwise_output_form`.
    ///
    /// This is a shape predicate, not full MIR/ABI validation or a shader-stage check. Failed
    /// scalar or struct layout queries are treated as non-matches rather than returned errors.
    ///
    /// # Panics
    ///
    /// Invalid semantic type IDs can panic during arena lookup; use the function's matching
    /// context.
    #[must_use]
    pub fn is_single_lane_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        Self::is_void_single_output_form(function, validation)
            && !body_has_tensor_elementwise(function)
    }

    /// Classify a vacuum-return mutable-output body that runs once per tensor element.
    ///
    /// Uses the same parameter and recipe restrictions as [`Self::is_single_lane_form`], but
    /// requires an elementwise collection call, tensor lift, or whole-local assignment into a
    /// mutable parameter. The statement test relies on previously validated types; it does not
    /// typecheck the assignment. A positive result selects per-element dispatch rather than
    /// sequential single-invocation dispatch. Layout-query failures yield non-matches, and this
    /// does not validate the complete ABI or stage.
    ///
    /// # Panics
    ///
    /// Invalid semantic type IDs can panic during arena lookup; use the function's matching
    /// context.
    #[must_use]
    pub fn is_elementwise_output_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        Self::is_void_single_output_form(function, validation)
            && body_has_tensor_elementwise(function)
    }

    /// The first `mut` parameter position and the further ones, when a void non-lane body
    /// declares two or more `mut` tensor outputs that all share the first one's domain.
    ///
    /// Every parameter must be a tensor, the body must be one straight-line block carrying no
    /// recipe op, as for the single-output forms, and no statement may read a `mut` parameter
    /// back. The result selects the
    /// single-output kernel form with the further outputs bound at their declared positions,
    /// so one dispatch writes every output. `None` keeps the one-output rules unchanged.
    #[must_use]
    fn same_domain_output_positions(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> Option<(usize, Vec<usize>)> {
        // One straight-line body: a loop or branch over several outputs is left to the
        // one-kernel-per-output decomposition.
        if function.params.len() < 2
            || function.blocks.len() != 1
            || is_lane_form(function)
            || !is_vacuum(function.return_ty, validation)
        {
            return None;
        }
        if crate::collection_ops::collection_ops_for_function(function)
            .into_iter()
            .any(crate::collection_recipe_ops::is_recipe_op)
        {
            return None;
        }
        let is_tensor = |param: &MirParam| {
            matches!(
                validation.types.get(param.ty.semantic_id()),
                Type::Tensor(..)
            )
        };
        if !function.params.iter().all(is_tensor) {
            return None;
        }
        let mut outputs = function
            .params
            .iter()
            .enumerate()
            .filter(|(_, param)| param.mode == MirParamMode::MutRef);
        let (first, output) = outputs.next()?;
        let rest: Vec<usize> = outputs.map(|(position, _)| position).collect();
        // A write-only output is never an input: a body that reads one back needs the
        // decomposition's named refusal rather than a kernel reading a launch snapshot.
        if rest.is_empty()
            || body_reads_mut_output(function)
            || !rest
                .iter()
                .all(|&position| same_output_domain(output, &function.params[position], validation))
        {
            return None;
        }
        Some((first, rest))
    }

    /// Check the shared parameter shape for sequential and elementwise output-parameter bodies.
    ///
    /// Recipe-bearing collection bodies use dedicated planning instead. Scalar `u32` is excluded to
    /// avoid accepting positional index parameters as ordinary scalar captures. Body elementwise
    /// classification is deliberately separate because it changes dispatch, not parameter binding.
    fn is_void_single_output_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        // A body carrying a tensor recipe (matmul, reduction, softmax, ...)
        // is that recipe's kernel, not a sequential one. The scalar `abs` /
        // `minimum` / `floor` / `sqrt` operations are not recipes.
        if body_has_recipe_op(function) {
            return false;
        }
        Self::single_explicit_tensor_output_position(
            function,
            validation,
            !body_has_tensor_elementwise(function),
        )
        .is_some()
    }

    /// Return the sole `mut` tensor output position for a void non-lane kernel whose parameters
    /// are all tensors, structs, optional single-lane vectors, or non-`u32` kernel scalars.
    fn single_explicit_tensor_output_position(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        allow_vector_params: bool,
    ) -> Option<usize> {
        if function.params.len() < 2
            || is_lane_form(function)
            || !is_vacuum(function.return_ty, validation)
        {
            return None;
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
            .enumerate()
            .filter(|(_, param)| param.mode == MirParamMode::MutRef);
        let (Some((output_position, output)), None) = (mut_params.next(), mut_params.next()) else {
            return None;
        };
        let all_admitted = is_tensor(output)
            && function.params.iter().all(|param| {
                is_tensor(param)
                    || allow_vector_params && single_lane_vector_param(param.ty, validation)
                    || genus_param_layout(param.ty, validation).is_ok_and(|genus| genus.is_some())
                    || Self::is_kernel_scalar_type(param.ty, validation).is_ok_and(|scalar| {
                        scalar && require_u32_index(param.ty, validation).is_err()
                    })
            });
        all_admitted.then_some(output_position)
    }

    /// Whether a void kernel has only read-only tensor parameters: a body with
    /// no output slot at all. Lane, mutable, and recipe-bearing forms keep their
    /// existing ABI selection.
    #[must_use]
    pub fn is_read_only_kernel_form(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
    ) -> bool {
        if !is_vacuum(function.return_ty, validation) || is_lane_form(function) {
            return false;
        }
        if function.params.is_empty()
            || function.params.iter().any(|param| {
                matches!(
                    param.mode,
                    MirParamMode::MutRef | MirParamMode::Lane | MirParamMode::LaneInherited
                )
            })
        {
            return false;
        }
        if crate::collection_ops::collection_ops_for_function(function)
            .into_iter()
            .any(crate::collection_recipe_ops::is_recipe_op)
        {
            return false;
        }
        function.params.iter().all(|param| {
            matches!(
                validation.types.get(param.ty.semantic_id()),
                Type::Tensor(..)
            )
        })
    }

    /// Build the read-only ABI: every tensor parameter is a read input, and
    /// the primary output is a vacuous alias of the first input so
    /// `resources()` exposes each physical slot once.
    fn read_only_kernel(
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        interner: Option<&Interner>,
        allow_host_owned_tensor_entry: bool,
    ) -> Result<Self, MirAbiError> {
        let mut input_resources = Vec::with_capacity(function.params.len());
        for (binding, param) in function.params.iter().enumerate() {
            input_resources.push(MirKernelResource {
                group: DEFAULT_KERNEL_RESOURCE_GROUP,
                binding: u32::try_from(binding)
                    .map_err(|_| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: device_view_element_type(
                    param.ty,
                    validation,
                    allow_host_owned_tensor_entry,
                )?,
                element_count: device_view_element_count_or_runtime(param.ty, validation)?,
                source_local: Some(param.local),
                source_name: param_source_name(param, interner),
                reduced_projection: None,
                class_origin: None,
            });
        }
        let input = input_resources
            .first()
            .cloned()
            .ok_or_else(|| MirAbiError::new(ERR_INDEXED_VIEW_REQUIRES_INPUT))?;
        let extra_inputs = input_resources.into_iter().skip(1).collect();
        Ok(Self {
            function: function.id,
            input: input.clone(),
            extra_inputs,
            output: input,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: called_builtins_for_function(function),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            // The body is sequential: one lane, independent of the input extents.
            dispatch_size: dispatch_size_for_1d_elements(1),
        })
    }

    /// Delegate implicit output-parameter binding while omitting the output from the input list.
    ///
    /// `output_position` must be a valid index selected from the one mutable tensor parameter.
    /// Despite the name, this adapter also handles elementwise output and explicit-output recipe
    /// bodies: the delegated constructor chooses per-element, recipe-contract, or one-invocation
    /// dispatch. The context supplies no builtin parameters.
    fn single_lane_kernel(
        function: &MirFunction,
        output_position: usize,
        context: IndexedViewKernelContext<'_>,
    ) -> Result<Self, MirAbiError> {
        // A further `mut` output is an output slot, never an input: it is bound at its own
        // declared position beside the primary output.
        let extra_outputs: Vec<(u32, MirParam)> = context
            .extra_output_positions
            .iter()
            .map(|&position| {
                let param = usize::try_from(position)
                    .ok()
                    .and_then(|position| function.params.get(position))
                    .ok_or_else(|| MirAbiError::new(ERR_KERNEL_RESOURCE_BINDING_OVERFLOW))?;
                Ok((position, param.clone()))
            })
            .collect::<Result<Vec<_>, MirAbiError>>()?;
        let inputs: Vec<MirParam> = function
            .params
            .iter()
            .enumerate()
            .filter(|(position, _)| {
                *position != output_position
                    && !context
                        .extra_output_positions
                        .contains(&(u32::try_from(*position).unwrap_or(u32::MAX)))
            })
            .map(|(_, param)| param.clone())
            .collect();
        Self::multi_input_indexed_view_kernel(
            function,
            &inputs,
            &function.params[output_position],
            &extra_outputs,
            None,
            context,
        )
    }

    /// Borrow the primary input followed by `extra_inputs` in stored order.
    /// A source-free returning reduction has no primary input: its stored slot is an exact
    /// output-role alias, which is omitted here.
    ///
    /// The list includes synthetic extent, scratch, and fault channels, not only declared read
    /// inputs; a fault record can even carry output role. No binding sort or filtering by
    /// kind/access occurs.
    pub fn input_resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        let output_only =
            self.input.role == MirKernelResourceRole::Output && self.input == self.output;
        std::iter::once(&self.input)
            .filter(move |_| !output_only)
            .chain(self.extra_inputs.iter())
    }

    /// Append caller-described accumulation state without assigning or validating its binding.
    ///
    /// The caller must supply coherent element types/counts, read-write accumulation semantics, and
    /// an unused binding consistent with its launch plan. This only mutates `accumulation_buffers`:
    /// it does not check capacity, reorder auxiliary channels, or recompute dispatch/reflection.
    /// Stored iteration places accumulation state after outputs; binding order uses the supplied
    /// slot.
    pub fn push_accumulation_buffer(&mut self, resource: MirKernelResource) {
        self.accumulation_buffers.push(resource);
    }

    /// Borrow the primary output followed by additional outputs in stored result/declaration order.
    ///
    /// Always yields at least one resource. Additional outputs can be returned tuple fields or
    /// mutable lane parameters, not just tuple fields. Does not include accumulation state or a
    /// fault record stored in `extra_inputs`. The primary output can alias the primary input in an
    /// in-place kernel.
    pub fn output_resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        std::iter::once(&self.output).chain(self.extra_outputs.iter())
    }

    /// Borrow every stored resource, suppressing the recognized primary in-place input/output
    /// alias.
    ///
    /// Visits the input list, primary output, additional outputs, then accumulation state. This
    /// includes all resource kinds and is neither strict role order nor binding order: auxiliary
    /// output-role fault metadata can live in the input list. Empty auxiliary lists add nothing.
    ///
    /// A source-free returning reduction omits its output-role placeholder input. Otherwise only
    /// the primary output is deduplicated: it must match the primary input's binding, nonempty
    /// source local, storage-buffer kind, read-write access, element type, and count. No general
    /// binding uniqueness or group check is performed; normal synthesis uses one group.
    /// Caller-built duplicate slots elsewhere remain visible. Use [`Self::resources_by_binding`]
    /// for launch-slot order.
    pub fn resources(&self) -> impl Iterator<Item = &MirKernelResource> {
        let output_aliases_input = self.input.binding == self.output.binding
            && self.input.source_local.is_some()
            && self.input.source_local == self.output.source_local
            && self.input.class_origin == self.output.class_origin
            && self.input.kind == MirKernelResourceKind::StorageBuffer
            && self.output.kind == MirKernelResourceKind::StorageBuffer
            && matches!(
                (self.input.access, self.output.access),
                (
                    MirKernelResourceAccess::ReadWrite,
                    MirKernelResourceAccess::ReadWrite
                ) | (MirKernelResourceAccess::Read, MirKernelResourceAccess::Read)
            )
            && self.input.element_ty == self.output.element_ty
            && self.input.element_count == self.output.element_count;
        self.input_resources()
            .chain(std::iter::once(&self.output).filter(move |_| !output_aliases_input))
            .chain(self.extra_outputs.iter())
            .chain(self.accumulation_buffers.iter())
    }

    /// Borrow [`Self::resources`] sorted by ascending binding number.
    ///
    /// Allocates a temporary vector of references and preserves encounter order for equal bindings.
    /// Sorting ignores groups and does not validate duplicates or fill gaps. Normal synthesis uses
    /// group zero; indexed data slots follow declaration positions even when output precedes an
    /// input. Synthetic channels follow data slots, so not every resulting slot denotes a source
    /// parameter.
    pub fn resources_by_binding(&self) -> impl Iterator<Item = &MirKernelResource> {
        let mut resources: Vec<&MirKernelResource> = self.resources().collect();
        resources.sort_by_key(|resource| resource.binding);
        resources.into_iter()
    }

    /// Find the first whole-dispatch count channel in `extra_inputs`.
    ///
    /// `None` means no `RuntimeExtent` resource is stored there, not a missing tensor-axis channel.
    /// Eligible synthesis adds at most one; this accessor neither checks uniqueness nor searches
    /// other lists. Consumers can use static guard bounds only when their launch form permits that
    /// fallback; a runtime-shaped elementwise launch needs a host-supplied count rather than a
    /// placeholder bound.
    #[must_use]
    pub fn runtime_extent(&self) -> Option<&MirKernelResource> {
        self.extra_inputs
            .iter()
            .find(|resource| resource.kind == MirKernelResourceKind::RuntimeExtent)
    }

    /// Merge declared and body-carried invocation builtin requirements in first-seen order.
    ///
    /// Declared builtin parameters precede `called_builtins`; duplicate identities are removed
    /// without sorting. Returns an owned empty vector when both sources are empty, not an implicit
    /// default builtin. Does not inspect callee bodies or add consumer-specific recipe/header
    /// requirements.
    #[must_use]
    pub fn header_builtins(&self) -> Vec<MirKernelBuiltin> {
        combined_builtin_dependencies(
            self.builtin_inputs.iter().map(|input| input.builtin),
            &self.called_builtins,
        )
    }

    /// Classify invocation-header requirements from [`Self::header_builtins`].
    ///
    /// An empty dependency list requests the conventional global-invocation header through
    /// `MirKernelBuiltinUsage::from_builtins`; it is not equivalent to that type's all-false
    /// `Default`. Backend spellings and any additional consumer dependencies remain outside this
    /// query.
    #[must_use]
    pub fn builtin_usage(&self) -> MirKernelBuiltinUsage {
        MirKernelBuiltinUsage::from_builtins(&self.header_builtins())
    }

    /// Select a static dispatch-axis bound for the consumer's first invocation builtin.
    ///
    /// Y/Z scalar ID variants select their respective axes. X IDs, vector ID variants, and all
    /// workgroup-size variants use X; workgroup-size values are constants rather than guard
    /// drivers. The consumer supplies the selected builtin because it can add header dependencies
    /// beyond the signature. Values above `u32::MAX` saturate to that maximum without returning an
    /// error.
    ///
    /// This is the raw dispatch extent, not universally a launched-thread count and not a runtime
    /// extent-channel read. Use [`Self::oob_guard_thread_coverage`] for checked global-ID coverage
    /// when matmul dispatch dimensions count workgroups rather than threads.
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

    /// Compute a checked global-invocation guard bound from this signature and its MIR body.
    ///
    /// `function` must be the body used to derive the signature and its current workgroup/dispatch.
    /// Global X/Y/Z IDs select that axis; vector global ID selects X. A body containing
    /// `TensorMatMul`, `TensorQuantizedMatMul`, or `TensorGroupedMatMul` counts dispatch in
    /// tiles/workgroups, so global thread coverage is `dispatch_size * workgroup` on the selected
    /// axis. Other bodies use the raw extent. This distinction prevents a tile-grid bound from
    /// discarding most launched threads.
    ///
    /// Returns `None` if global coverage multiplication overflows `u64` or the result cannot fit
    /// `u32`; consumers must refuse that guard rather than truncate it. Non-global builtins always
    /// return `Some` of [`Self::oob_guard_limit`], including its saturating behavior. No runtime
    /// count channel is read, and per-element or per-output bounds remain separate consumer
    /// obligations.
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

/// Whether the function body carries a collection recipe op (`matmul`, `transpose`, etc.).
fn body_has_recipe_op(function: &MirFunction) -> bool {
    crate::collection_ops::collection_ops_for_function(function)
        .into_iter()
        .any(crate::collection_recipe_ops::is_recipe_op)
}

/// Detect statement shapes that distinguish per-element output bodies from sequential bodies.
///
/// Accepts an elementwise collection operation, any tensor lift, or a whole-place operand assigned
/// to an unprojected mutable parameter local. The assignment arm checks no tensor types itself and
/// is intended for the parameter shapes already filtered by `is_void_single_output_form`. Scans
/// stored statements, including unreachable blocks, without inspecting callees or terminators.
fn body_has_tensor_elementwise(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::Collection(op) => {
                    crate::collection_recipe_ops::is_elementwise_collection_op(*op)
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

/// Named refusal for an optional kernel result on a body that is not a whole-grid reduction.
///
/// Presence of an optional scalar comes from the reduction's source extent, so a
/// body with no grid-reduction node has nothing to derive it from.
pub const ERR_OPTIONAL_RESULT_OUTSIDE_GRID_REDUCE: &str = "mir_optional_result_outside_grid_reduce";

/// Require an optional kernel return to belong to a whole-grid reduction.
///
/// Success only means the body has a grid-reduction node or the return is not
/// optional; it is not ABI admission for the optional result itself.
fn reject_optional_result_outside_grid_reduction(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<(), MirAbiError> {
    if grid_reduce_node(function).is_some() {
        return Ok(());
    }
    if !crate::abi::is_optional_result(&validation.types, function.return_ty.semantic_id()) {
        return Ok(());
    }
    Err(MirAbiError::with_detail(
        "an optional kernel return needs a whole-grid reduction to carry presence",
        ERR_OPTIONAL_RESULT_OUTSIDE_GRID_REDUCE,
        "return",
    ))
}

#[cfg(test)]
#[path = "multi_output_test.rs"]
mod multi_output_tests;
#[cfg(test)]
#[path = "signature_test.rs"]
mod tests;
