//! Recipe selection for decomposed MIR kernels, shared matmul type/shape readers, and scan plans.
//!
//! Decomposition in `crate::kernel_decomposition` supplies a synthetic function and the original
//! function as read context. Both must retain the same local identities, and their types must
//! belong to the supplied `MirValidationContext` and layout table. The slice is expected to have
//! already been split at recipe boundaries; this module rejects distinct recipe kinds, not
//! repeated statements of the same kind. It does not validate arbitrary MIR or allocate IDs.
//!
//! `resolve_subchain_plan` classifies the live collection-op set, then uses the recipe-only
//! signatures in `subchain_signatures.rs` and constructors in `crate::kernel_plan`. Emission
//! signatures and cross-kernel resource wiring belong to that sibling file and
//! `crate::device_program`. The separate `scan_plan` helper serves the whole-function plan scan
//! in `mapping.rs` and device-program construction; scan intrinsics are not collection recipes.
//!
//! Results are owned plans or arena-local type/shape facts. Unsupported or inconsistent facts
//! return `PlanMappingError`; scan failures use a detail `String` for callers to wrap. No helper
//! emits diagnostics, mutates MIR or arenas, performs I/O, or launches tools. Callers must uphold
//! validated operand arities and arena identities; these readers are not a recovery boundary.

use super::subchain_signatures::scatter_add_shape_signature;
use super::{
    PlanMappingError, contract_shape_signature, first_collection_call,
    is_elementwise_collection_op, is_recipe_op, is_transformer_recipe_op, plan_for_collection_op,
    transformer_shape_signature,
};
use crate::kernel_plan::{CollectionKernelPlan, MatMulShapes};
use radix_mir::abi::{
    CollectionOpContract, MatMulDispatch, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelSignature, collection_op_contract,
};
use radix_mir::{
    MirCollectionOp, MirFunction, MirLayoutKind, MirOperand, MirStatementKind, MirType,
    MirValidationContext,
};

// ---------------------------------------------------------------------------
// SUBCHAIN PLAN RESOLUTION
// ---------------------------------------------------------------------------

/// Resolve a decomposition slice's collection recipe, or its elementwise classification.
///
/// `function` must be a typed slice with at most one live recipe statement. `read_context` must
/// share its local IDs; use the original function so reads in later slices retain earlier
/// results. The operation census is deduplicated by kind and uses conservative whole-function
/// local reads, not CFG liveness. The separate stability Max/Min test examines `function` itself.
///
/// Distinct recipe kinds are refused. If no recipe survives, even in an empty collection-op set,
/// the result is `CollectionKernelPlan::Elementwise`; this does not certify the remaining MIR as
/// device-emittable. Multiple occurrences of one recipe kind are not rejected here:
/// decomposition owns that split. Transformer-classified recipes use typed shape/operand facts;
/// other recipes use `collection_op_contract` and a recipe-only signature. Runtime matmul skips
/// the literal-only shape reader because its grid is a launch-time fact.
///
/// # Errors
/// Returns `PlanMappingError` for an unclassified collection op, distinct recipe kinds, failed
/// ABI contract/signature resolution, or typed facts that no recipe constructor accepts. Failure
/// never selects an elementwise fallback. Inputs and arenas are not modified.
///
/// # Panics
/// Recipe constructors and signature readers assume validated call arities. Literal matmul
/// output arithmetic also assumes a representable `u64` count; overflow can panic with overflow
/// checks enabled. This resolver does not turn violations of those preconditions into errors.
pub fn resolve_subchain_plan(
    function: &MirFunction,
    read_context: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<CollectionKernelPlan, PlanMappingError> {
    if crate::elementwise_plan::function_uses_complex_element(function, validation) {
        return Err(PlanMappingError::mapping(
            "complex tensor elements are not supported in KIR device plans yet",
        )
        .with_arg("reason", crate::elementwise_plan::COMPLEX_ELEMENT_NOT_YET));
    }
    let mut ops =
        radix_mir::collection_ops::collection_ops_with_read_context(function, read_context);
    // A resident transpose rides its product as the out-major right operand
    // (`radix_mir::resident_transpose`); only a transpose that is not one is a recipe here.
    let residents = radix_mir::resident_transpose::resident_transposes(function, validation);
    if !residents.is_empty() && !has_non_resident_transpose(function, &residents) {
        ops.retain(|op| *op != MirCollectionOp::TensorTranspose);
    }
    let stability_max_dead = radix_mir::abi::stability_max_is_dead(function);
    let mut recipe_op: Option<MirCollectionOp> = None;
    for op in ops {
        // An unused stability extremum must not select a reduction recipe for an otherwise
        // elementwise slice. This separate predicate uses the slice, unlike the op census's
        // original-function read context.
        if stability_max_dead
            && matches!(op, MirCollectionOp::TensorMax | MirCollectionOp::TensorMin)
        {
            continue;
        }
        if is_recipe_op(op) {
            if let Some(existing) = recipe_op
                && existing != op
            {
                return Err(PlanMappingError::mapping(format!(
                    "subchain op set mixes distinct recipes ({existing:?} and {op:?}); \
                         the decomposition must split them into separate kernels"
                )));
            }
            recipe_op = Some(op);
        } else if !is_elementwise_collection_op(op) && !super::is_pointwise_scalar_math(op) {
            return Err(super::unplanned_collection_op(op));
        }
    }
    let product_view = if recipe_op == Some(MirCollectionOp::TensorMatMul) {
        crate::product_view::product_view_in_slice(function, read_context, validation)
    } else {
        None
    };
    let permutes: Vec<_> = function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter().enumerate())
        .filter(|(index, statement)| {
            !residents.iter().any(|resident| resident.is_view_statement(statement))
                // A product view is admitted only for a single-block slice.
                && !product_view.as_ref().is_some_and(|(chain, _)| chain.contains(index))
        })
        .filter_map(|(_, statement)| match super::recipe_statement(statement) {
            Some(super::RecipeStatement::Permute(statement)) => {
                super::permute_statement_is_live(read_context, statement).then_some(statement)
            }
            _ => None,
        })
        .collect();
    if !permutes.is_empty() {
        if recipe_op.is_some() {
            return Err(PlanMappingError::mapping(
                "subchain mixes permutation with another recipe",
            ));
        }
        return CollectionKernelPlan::from_permute_chain(function, &permutes, validation)
            .ok_or_else(|| {
                let projected = permutes.iter().any(|statement| {
                    matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.args.as_slice(), [MirOperand::Place(place)] if !place.projections.is_empty()))
                });
                PlanMappingError::mapping(if projected {
                    "a projected tensor permute without an in-place consumer or materialization"
                } else {
                    "invalid static tensor permute chain"
                })
            });
    }
    let Some(recipe_op) = recipe_op else {
        return Ok(CollectionKernelPlan::Elementwise);
    };
    if recipe_op == MirCollectionOp::TensorScatterAdd {
        let signature = scatter_add_shape_signature(function, validation)?;
        return CollectionKernelPlan::from_transformer_op(
            &signature, function, validation, recipe_op,
        )
        .ok_or_else(|| {
            PlanMappingError::mapping(
                "scatter-add has no kernel plan under its typed ids, updates and result facts",
            )
        });
    }
    if is_transformer_recipe_op(recipe_op) {
        // This classification uses shape/constant facts directly, even for row recipes that
        // can also receive a specialized ABI contract. Keep the same recipe constructor as
        // the whole-function scan rather than routing by the presence of that contract.
        let signature = transformer_shape_signature(function, recipe_op, validation)?;
        return CollectionKernelPlan::from_transformer_op(
            &signature, function, validation, recipe_op,
        )
        .ok_or_else(|| {
            PlanMappingError::mapping(format!(
                "collection op {recipe_op:?} has no kernel plan under its typed facts \
                 (axis/epsilon from the const operands, shapes from the tensor types)"
            ))
        });
    }
    let contract = collection_op_contract(function, validation)?.ok_or_else(|| {
        PlanMappingError::mapping(format!(
            "collection op {recipe_op:?} has a recipe but no resolved dispatch contract"
        ))
    })?;
    let signature = contract_shape_signature(function, &contract, validation)?;
    let runtime_matmul = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Runtime,
    };
    let shapes = if recipe_op == MirCollectionOp::TensorMatMul && contract != runtime_matmul {
        kernel_matmul_shapes(function, validation)?
    } else {
        None
    };
    let mut plan = plan_for_collection_op(&signature, &contract, recipe_op, shapes)?;
    if let Some((_, view)) = product_view {
        let CollectionKernelPlan::TiledMatMul(matmul) = &mut plan else {
            return Err(PlanMappingError::mapping(
                "a strided right operand without a product plan",
            ));
        };
        matmul.right_view = Some(view);
    }
    if residents.is_empty() {
        return Ok(plan);
    }
    match plan {
        CollectionKernelPlan::TiledMatMul(mut plan) if plan.batch == 1 && plan.right_batch == 1 => {
            plan.right_transposed = true;
            Ok(CollectionKernelPlan::TiledMatMul(plan))
        }
        other => Err(PlanMappingError::mapping(format!(
            "a resident transpose needs an unbatched matmul recipe, but the slice resolves to {other:?}"
        ))),
    }
}

/// Whether the slice carries a transpose call that is not one of `residents`.
fn has_non_resident_transpose(
    function: &MirFunction,
    residents: &[radix_mir::resident_transpose::ResidentTranspose],
) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            radix_mir::collection_ops::statement_collection_op(statement)
                == Some(MirCollectionOp::TensorTranspose)
        })
        .any(|statement| {
            !residents
                .iter()
                .any(|resident| resident.is_view_statement(statement))
        })
}

/// Read literal matmul dimensions and scalar operand layouts from the first matmul call.
///
/// Returns `Ok(None)` only when no `TensorMatMul` runtime-call statement exists. Selection is in
/// block/statement vector order, not execution order. The usual form is rank-2 left and rank-1
/// or rank-2 right; a rank-1 right is promoted with `n = 1`. Batched forms admit left rank 3 or 4
/// and right rank 2 through the left rank, with the right batch axes matching a prefix of the
/// left batch axes. The returned `m`, `k`, and `n` are trailing contraction dimensions, not full
/// buffer counts; signature construction retains the batch extents separately.
///
/// Operand types come from locals, temporaries, or defined values in `function`, and must use
/// `validation`'s arenas. Scalar device-view layouts are carried separately for each operand,
/// allowing consumers to distinguish, for example, BF16 loads from output arithmetic.
///
/// # Errors
/// Returns `PlanMappingError` for arity other than two, unavailable operand types/layouts,
/// non-tensor or runtime dimensions, unsupported ranks, mismatched batch/inner dimensions, or
/// non-device-view/vector-element layouts. Runtime matmul callers must bypass this reader.
pub(super) fn kernel_matmul_shapes(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<MatMulShapes>, PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |op| op == MirCollectionOp::TensorMatMul)
    else {
        return Ok(None);
    };
    if call.args.len() != 2 {
        return Err(PlanMappingError::mapping(
            "matmul requires exactly two tensor operands",
        ));
    }
    let left_ty = radix_mir::local_ty::operand_ty(function, &call.args[0])
        .ok_or_else(|| PlanMappingError::mapping("matmul left operand has no local type"))?;
    let right_ty = radix_mir::local_ty::operand_ty(function, &call.args[1])
        .ok_or_else(|| PlanMappingError::mapping("matmul right operand has no local type"))?;
    let left_all = radix_mir::tensor_type::tensor_dims(left_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    let right_all = radix_mir::tensor_type::tensor_dims(right_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    if left_all
        .iter()
        .chain(&right_all)
        .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Runtime))
    {
        // Runtime matmul has its own plan arm, but `MatMulShapes` cannot encode dynamic axes.
        // Reject accidental use of this literal reader rather than inventing static dimensions.
        return Err(PlanMappingError::mapping(
            "matmul with run-time extents has no kernel plan yet",
        ));
    }
    let left_dims = radix_mir::tensor_type::tensor_literal_dims(left_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    let right_dims = radix_mir::tensor_type::tensor_literal_dims(right_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    // A rank-3/4 receiver with a rank-2+ right operand is the batched
    // contraction; the right operand's leading batch dims must be a prefix
    // of the receiver's (the shared head count). The plan's batch counts
    // derive from the signature's resource extents in `from_contract`;
    // this resolver pins the dims law.
    let batched_rank = left_dims.len() >= 3
        && left_dims.len() <= 4
        && right_dims.len() >= 2
        && right_dims.len() <= left_dims.len();
    if batched_rank {
        for axis in 0..right_dims.len() - 2 {
            if left_dims[axis] != right_dims[axis] {
                return Err(PlanMappingError::mapping(
                    "batched matmul requires the right operand's leading batch dims to be a prefix of the left operand's batch dims",
                ));
            }
        }
        if left_dims[left_dims.len() - 1] != right_dims[right_dims.len() - 2] {
            return Err(PlanMappingError::mapping(
                "matmul inner dimensions must match",
            ));
        }
    } else if left_dims.len() != 2 || !(1..=2).contains(&right_dims.len()) {
        return Err(PlanMappingError::mapping(
            "matmul requires a rank-2 left tensor and rank-1 or rank-2 right tensor",
        ));
    } else if left_dims[1] != right_dims[0] {
        return Err(PlanMappingError::mapping(
            "matmul inner dimensions must match",
        ));
    }
    let left_layout = validation
        .layouts
        .layout_for_type(left_ty)
        .map_err(|error| PlanMappingError::mapping(error.message))?;
    let right_layout = validation
        .layouts
        .layout_for_type(right_ty)
        .map_err(|error| PlanMappingError::mapping(error.message))?;
    let (MirLayoutKind::DeviceView(left_view), MirLayoutKind::DeviceView(right_view)) =
        (&left_layout.kind, &right_layout.kind)
    else {
        return Err(PlanMappingError::mapping(
            "matmul operands require device-view layouts",
        ));
    };
    let (Some(left_element), Some(right_element)) =
        (left_view.element.scalar(), right_view.element.scalar())
    else {
        return Err(PlanMappingError::mapping(
            "matmul operands cannot be vector-element device views",
        ));
    };
    // Batched trailing dims: the last two axes are the contraction's
    // [M, K] / [K, N]; rank-2 keeps `right_dims.get(1)` (the promoted
    // rank-1 RHS carries N = 1).
    let (m_index, k_index) = if left_dims.len() >= 3 {
        (left_dims.len() - 2, left_dims.len() - 1)
    } else {
        (0, 1)
    };
    let n = if right_dims.len() >= 2 {
        right_dims[right_dims.len() - 1]
    } else {
        1
    };
    Ok(Some(MatMulShapes {
        m: left_dims[m_index],
        k: left_dims[k_index],
        n,
        left_layout: left_element,
        right_layout: right_element,
    }))
}

/// Read the first matmul call's operand types without requiring literal dimensions.
///
/// Types are resolved from the function's local, temporary, or value definitions; no tensor,
/// rank, or layout check is made here. Signature builders use these types to count full batched
/// buffer extents rather than just the trailing contraction dimensions.
///
/// # Errors
/// Returns `PlanMappingError` when no matmul call exists or either operand type is unavailable.
///
/// # Panics
/// Panics if the selected call has fewer than two arguments. Callers must establish its arity
/// through MIR validation or contract resolution before using this unchecked reader.
pub(super) fn matmul_operand_tys(
    function: &MirFunction,
) -> Result<(MirType, MirType), PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |op| op == MirCollectionOp::TensorMatMul)
    else {
        return Err(PlanMappingError::mapping(
            "matmul subchain has no TensorMatMul statement",
        ));
    };
    let left_ty = radix_mir::local_ty::operand_ty(function, &call.args[0])
        .ok_or_else(|| PlanMappingError::mapping("matmul left operand has no local type"))?;
    let right_ty = radix_mir::local_ty::operand_ty(function, &call.args[1])
        .ok_or_else(|| PlanMappingError::mapping("matmul right operand has no local type"))?;
    Ok((left_ty, right_ty))
}

/// Read the declared result type of the first matmul runtime-call statement.
///
/// The returned handle belongs to the function's type arena. This reader does not verify that
/// it is a tensor or that its shape agrees with the operands; the runtime signature builder
/// passes it to the checked device-view count reader to reject invalid literal extents.
///
/// # Errors
/// Returns `PlanMappingError` when no `TensorMatMul` runtime-call statement exists.
pub(super) fn matmul_return_ty(function: &MirFunction) -> Result<MirType, PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |op| op == MirCollectionOp::TensorMatMul)
    else {
        return Err(PlanMappingError::mapping(
            "matmul subchain has no TensorMatMul statement",
        ));
    };
    Ok(call.return_ty)
}

/// Build the three-stage prefix-scan plan shared by whole-function planning and construction.
///
/// `signature` must describe `function` using the same local IDs and validation arenas. The
/// first scan recognized by `abi::scan_node` supplies the alias-resolved source local, rank,
/// group axes, and reverse flag. `Ok(None)` means no scan with a local-place source was found;
/// this helper neither diagnoses malformed scan operands nor counts competing scan nodes.
///
/// The source is recorded as a zero-based ordinal among storage buffers in binding order,
/// not as a binding number: intervening extent/fault resources must not shift buffer indexing.
/// The group count is the checked axis product, one for an absent or empty group. Output cell
/// width comes from the first non-read resource with a source local in binding order, falling
/// back to the primary output only when no such resource exists. Scratch summary layout comes
/// from `abi::scan_partial_layout`, independently of that output-width selection.
///
/// The plan carries the shared grid-reduction workgroup and partial-block cap; this function
/// constructs no scratch buffers and performs no dispatch.
///
/// # Errors
/// Returns a compiler-facing detail `String` if the source has no storage-buffer resource,
/// the group count is zero, overflows, or exceeds `u32`, the selected output lacks a supported
/// scalar byte width, or the scan summary layout cannot be built. Callers wrap the detail in
/// their own error surface; no diagnostic is emitted here.
pub(crate) fn scan_plan(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionKernelPlan>, String> {
    let Some((scan, source)) = radix_mir::abi::scan_node(function) else {
        return Ok(None);
    };
    let source_resource = signature
        .resources_by_binding()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        .position(|resource| resource.source_local == Some(source))
        .ok_or_else(|| "scan source has no storage-buffer resource".to_owned())?;
    let groups = scan
        .group
        .as_ref()
        .map_or(Some(1u64), |group| {
            group
                .axes
                .iter()
                .try_fold(1u64, |n, axis| n.checked_mul(axis.extent))
        })
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| "scan group domain exceeds device capacity".to_owned())?;
    let element_bytes = signature
        .resources_by_binding()
        .find(|resource| {
            resource.access != MirKernelResourceAccess::Read && resource.source_local.is_some()
        })
        .or(Some(&signature.output))
        .and_then(|resource| validation.layouts.layout_for_type(resource.element_ty).ok())
        .and_then(|layout| match layout.kind {
            radix_mir::MirLayoutKind::Scalar(scalar) => {
                radix_mir::abi::kernel_element_byte_width(scalar).ok()
            }
            _ => None,
        })
        .map(u32::from)
        .ok_or_else(|| "scan output element width is unsupported".to_owned())?;
    let partial_layout =
        radix_mir::abi::scan_partial_layout(scan, validation).map_err(|error| error.message)?;
    Ok(Some(CollectionKernelPlan::Scan {
        source_resource,
        rank: scan.rank,
        workgroup: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
        blocks_cap: crate::kernel_plan::GRID_REDUCE_PARTIALS_CAP,
        group_count: groups,
        partial_layout,
        element_bytes,
        reverse: scan.reverse,
    }))
}
