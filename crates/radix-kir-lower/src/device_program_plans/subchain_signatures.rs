//! Recipe-only and emission signatures for decomposed `MIR` kernels.
//!
//! `contract_shape_signature` and `transformer_shape_signature` reconstruct the resources and
//! launch facts used by recipe constructors in `crate::kernel_plan`. A synthetic slice need not
//! have the parameter/return relationship required by whole-function `ABI` synthesis. The emission
//! builders add cross-slice data-flow inputs and consumed outputs; the explicit-output builder
//! delegates indexed stores to the whole-function `ABI`; literal transpose slices bind their
//! explicit output using the recipe contract instead.
//! Recipe selection belongs to `subchain_resolution.rs`, not to these signature builders.
//!
//! Inputs are a typed synthetic `MirFunction`, its resolved contract or selected recipe op, and
//! matching `MirValidationContext` type/layout arenas. Emission also needs an ordered output-local
//! list; source-aware forms accept the original function for reduced-buffer producer facts. A
//! slice and its source must retain the same local IDs. Interner-dependent ABI synthesis also
//! requires the matching symbol interner. These helpers do not validate arbitrary `MIR`.
//!
//! Results are owned `MirKernelSignature` values whose type handles still refer to those arenas.
//! Buffer counts are elements, not bytes. `RUNTIME_SHAPED_ELEMENT_COUNT` is a launch-time marker,
//! never an allocation size. Source-local identity, reduced projections, and counts must agree
//! between producer and consumer resources; source-aware builders preserve direct `SumAxis` facts.
//! Recipe builders retain their derived primary output even when the supplied output list is
//! empty; the elementwise builder requires a primary output. Optional source locals mean no
//! recoverable local identity, not an unresolved name to guess downstream.
//!
//! Failures return `PlanMappingError` details for the caller to diagnose. Queries may instead
//! return `false`/`None` without diagnosing missing facts, as documented below. Functions and
//! arenas are borrowed read-only; only returned signatures or a borrowed mutable signature
//! are changed. No text is emitted, files accessed, or tools launched. `crate::device_program`
//! consumes emission signatures for buffer wiring; `carried_facts.rs` checks carried agreement.

use super::{
    PlanMappingError, is_contract_recipe_op, is_recipe_op, kernel_matmul_shapes,
    matmul_operand_tys, matmul_return_ty,
};
use radix_lexer::Interner;
use radix_mir::abi::{
    CollectionOpContract, MatMulDispatch, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
};
use radix_mir::{
    MirCollectionOp, MirConstant, MirFunction, MirIntrinsic, MirKernelDispatchSize, MirLayoutKind,
    MirLocalId, MirOperand, MirPlaceBase, MirRuntimeCall, MirScalarLayout, MirStatementKind,
    MirType, MirValidationContext, MirValueKind, MirWorkgroupSize,
};
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Visit collection runtime calls in block/statement vector order, returning the first match.
///
/// The callback receives the op, call, and optional destination; `None` continues the scan.
/// Returning `None` for every visit permits a full census with callback-owned state. This is
/// syntactic traversal, not CFG execution order, liveness, or validation of call operands.
fn find_collection_call<'a, T>(
    function: &'a MirFunction,
    mut visit: impl FnMut(
        MirCollectionOp,
        &'a MirRuntimeCall,
        Option<&'a radix_mir::MirPlace>,
    ) -> Option<T>,
) -> Option<T> {
    // A resident transpose shares its product's slice as the out-major right operand; it is
    // never the slice's recipe, so the scans below do not see it.
    let residents = radix_mir::resident_transpose::structural_resident_transposes(function);
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(op) = radix_mir::collection_ops::statement_collection_op(statement) else {
                continue;
            };
            if residents
                .iter()
                .any(|resident| resident.is_view_statement(statement))
            {
                continue;
            }
            let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
                continue;
            };
            if let Some(found) = visit(op, call, destination.as_ref()) {
                return Some(found);
            }
        }
    }
    None
}

/// Borrow the first collection runtime call whose op passes `pred`, plus its destination.
///
/// `None` means no matching statement; a matched call can itself have no destination. Scanning
/// uses block/statement vector order and does not filter dead results or inspect terminators.
/// Callers must already know the relevant recipe is unique and its operands are well formed.
pub(crate) fn first_collection_call(
    function: &MirFunction,
    pred: impl Fn(MirCollectionOp) -> bool,
) -> Option<(&MirRuntimeCall, Option<&radix_mir::MirPlace>)> {
    find_collection_call(function, |op, call, dest| pred(op).then_some((call, dest)))
}

/// Extract a tensor's semantic element type using the matching validation type arena.
///
/// Rejects a non-tensor with `PlanMappingError`; does not check rank, dimensions, or element
/// layout. The result is a semantic type handle without a separately assigned `MIR` layout `ID`.
fn tensor_element_ty(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, PlanMappingError> {
    let Type::Tensor(element, _) = validation.types.get(ty.semantic_id()) else {
        return Err(PlanMappingError::mapping(
            "recipe operand requires a tensor type",
        ));
    };
    Ok(MirType::semantic(*element))
}

/// Preserve the declared element of an empty recipe resource, including tensor aliases.
fn empty_resource_element_ty(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, PlanMappingError> {
    radix_mir::abi::tensor_element_type(ty, validation)
        .ok_or_else(|| PlanMappingError::mapping("empty recipe resource requires a tensor type"))
}

/// Admit shared kernel-cell scalar layouts except `F64` for cross-subchain transport.
///
/// End-to-end `F64` transport on this path is not verified. The shared `ABI`'s wider scalar
/// surface therefore does not authorize `F64` data-flow resources here.
fn is_subchain_data_flow_scalar_layout(scalar: MirScalarLayout) -> bool {
    scalar != MirScalarLayout::F64 && radix_mir::tensor_type::is_kernel_element_layout(scalar)
}

/// Resolve a literal-sized data-flow resource to its element type and element count.
///
/// `ty` must belong to `validation`'s arenas. Tensors use their semantic element type and a
/// checked flattened dimension product; supported scalars keep their own type and count one.
/// An empty dimension list has product one. This does not allocate or bind a buffer.
///
/// # Errors
/// Returns `PlanMappingError` for missing layouts, non-tensor device views, runtime dimensions,
/// zero/overflowing/reserved-marker literal products, unsupported scalars (including `F64`), or
/// layouts other than a device view or admitted scalar.
pub(crate) fn data_flow_element_ty_and_count(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<(MirType, u64), PlanMappingError> {
    if crate::elementwise_plan::is_complex_element(ty, validation) {
        return Err(PlanMappingError::mapping(
            "complex tensor elements are not supported in KIR device plans yet",
        )
        .with_arg("reason", crate::elementwise_plan::COMPLEX_ELEMENT_NOT_YET));
    }
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| PlanMappingError::mapping(error.message))?;
    match layout.kind {
        MirLayoutKind::Scalar(scalar) if is_subchain_data_flow_scalar_layout(scalar) => Ok((ty, 1)),
        MirLayoutKind::Scalar(scalar) => Err(PlanMappingError::mapping(format!(
            "kernel scalar layout {}",
            scalar.spelling()
        ))),
        MirLayoutKind::DeviceView(_) => {
            let element_ty = tensor_element_ty(ty, validation)?;
            let dims = radix_mir::tensor_type::tensor_literal_dims(ty, validation)
                .map_err(PlanMappingError::mapping)?;
            let count = literal_dim_product(&dims)?;
            Ok((element_ty, count))
        }
        _ => Err(PlanMappingError::mapping(
            "data-flow input requires a tensor or kernel-scalar type",
        )),
    }
}

/// Count literal resource elements, rejecting zero, overflow, and the reserved runtime marker.
///
/// An empty list has product one. The shared dimension checker keeps literal counts distinct
/// from launch-bound counts; its failure detail is wrapped as `PlanMappingError`.
fn literal_dim_product(dims: &[u64]) -> Result<u64, PlanMappingError> {
    let typed_dims = dims
        .iter()
        .copied()
        .map(radix_mir::tensor_type::Dim::Literal)
        .collect::<Vec<_>>();
    radix_mir::tensor_type::dims_product_checked(&typed_dims).map_err(PlanMappingError::mapping)
}

fn literal_dim_product_allow_empty(dims: &[u64]) -> Result<u64, PlanMappingError> {
    let dims = dims
        .iter()
        .copied()
        .map(radix_mir::tensor_type::Dim::Literal)
        .collect::<Vec<_>>();
    radix_mir::tensor_type::dims_product_allow_empty(&dims).map_err(PlanMappingError::mapping)
}

/// Resolve a data-flow resource while preserving launch-bound tensor extents.
///
/// Uses the same arena and scalar contracts as `data_flow_element_ty_and_count`. A tensor with
/// any runtime axis returns `RUNTIME_SHAPED_ELEMENT_COUNT`, not a partial dimension product.
/// All literal factors are still checked, so a dynamic axis cannot hide zero or overflow.
///
/// # Errors
/// Returns `PlanMappingError` for unavailable layouts, unsupported scalar/aggregate types, or
/// invalid literal factors/products. Runtime axes alone are accepted rather than diagnosed.
pub(crate) fn data_flow_element_ty_and_count_or_runtime(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<(MirType, u64), PlanMappingError> {
    data_flow_count(ty, validation, false)
}

fn data_flow_count(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    allow_empty: bool,
) -> Result<(MirType, u64), PlanMappingError> {
    if crate::elementwise_plan::is_complex_element(ty, validation) {
        return Err(PlanMappingError::mapping(
            "complex tensor elements are not supported in KIR device plans yet",
        )
        .with_arg("reason", crate::elementwise_plan::COMPLEX_ELEMENT_NOT_YET));
    }
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .map_err(|error| PlanMappingError::mapping(error.message))?;
    match layout.kind {
        MirLayoutKind::Scalar(scalar) if is_subchain_data_flow_scalar_layout(scalar) => Ok((ty, 1)),
        MirLayoutKind::Scalar(scalar) => Err(PlanMappingError::mapping(format!(
            "kernel scalar layout {}",
            scalar.spelling()
        ))),
        MirLayoutKind::DeviceView(_) => {
            let element_ty = tensor_element_ty(ty, validation)?;
            let dims = radix_mir::tensor_type::tensor_dims(ty, validation)
                .map_err(PlanMappingError::mapping)?;
            let count = if allow_empty {
                radix_mir::tensor_type::dims_product_allow_empty(&dims)
            } else {
                radix_mir::tensor_type::dims_product_checked(&dims)
            };
            let count = match count {
                Ok(count) => count,
                Err(radix_mir::tensor_type::NON_LITERAL_DIM_MESSAGE) => {
                    radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
                }
                Err(message) => return Err(PlanMappingError::mapping(message)),
            };
            Ok((element_ty, count))
        }
        _ => Err(PlanMappingError::mapping(
            "data-flow input requires a tensor or kernel-scalar type",
        )),
    }
}

/// Read the first operand type of the first runtime call for the requested recipe op.
///
/// The caller selects the recipe rather than accepting an earlier folded elementwise op.
/// Returns `PlanMappingError` for an absent call, argument, or operand type. Local, temporary,
/// and defined-value types are accepted here; tensor/layout checks belong to the caller.
fn recipe_operand_ty(
    function: &MirFunction,
    op: MirCollectionOp,
) -> Result<MirType, PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |found| found == op) else {
        return Err(PlanMappingError::mapping(format!(
            "recipe op {op:?} statement not found in the subchain body"
        )));
    };
    call.args
        .first()
        .and_then(|arg| radix_mir::local_ty::operand_ty(function, arg))
        .ok_or_else(|| {
            PlanMappingError::mapping(format!("{op:?} recipe operand has no local type"))
        })
}

/// Construct a group-zero read-only storage buffer with the supplied element count.
///
/// The caller owns count/type validity and binding uniqueness. Source local, source name, and
/// reduced projection start absent; no identity is inferred from the binding or tensor shape.
fn storage_input(binding: u32, element_ty: MirType, count: u64) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty,
        element_count: count,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// Construct a group-zero write-only storage buffer without source identity or projection.
///
/// `count` is an element count or the runtime-shaped marker, not bytes. The caller must supply
/// a valid element type/count and a free binding, and attach any known local identity.
fn storage_output(binding: u32, element_ty: MirType, count: u64) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Output,
        access: MirKernelResourceAccess::Write,
        element_ty,
        element_count: count,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// Build the resources for a materialized permute slice.
pub(crate) fn permute_subchain_signature(
    function: &MirFunction,
    plan: &crate::kernel_plan::PermutePlan,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    output_param: Option<MirLocalId>,
    source: &MirFunction,
) -> Result<MirKernelSignature, PlanMappingError> {
    let statement = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find(|statement| {
            matches!(&statement.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(call.intrinsic, MirIntrinsic::TensorPermute(_)))
        })
        .ok_or_else(|| PlanMappingError::mapping("missing permute statement"))?;
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        return Err(PlanMappingError::mapping("missing permute statement"));
    };
    let operand = crate::kernel_plan::permute_input_origin(function, statement)
        .ok_or_else(|| PlanMappingError::mapping("permute source is not a subchain input"))?;
    let operand_ty = radix_mir::local_ty::operand_ty(function, &call.args[0])
        .ok_or_else(|| PlanMappingError::mapping("missing permute operand type"))?;
    let element = tensor_element_ty(operand_ty, validation)?;
    let mut signature = MirKernelSignature {
        function: function.id,
        input: storage_input_with_local(0, element, plan.elements, operand),
        extra_inputs: Vec::new(),
        output: storage_output(1, element, plan.elements),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: plan.workgroup,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize {
            x: plan.elements,
            y: 1,
            z: 1,
        },
    };
    if output_param.is_some() && !outputs.is_empty() {
        return Err(PlanMappingError::mapping(
            "permute has conflicting output bindings",
        ));
    }
    crate::kernel_plan::CollectionKernelPlan::Permute(plan.clone())
        .validate()
        .map_err(|error| PlanMappingError::mapping(error.to_string()))?;
    signature.output.source_local = output_param.or_else(|| outputs.first().copied());
    if let Some(output) = signature.output.source_local {
        let output_ty = function_local_ty(function, output)?;
        let dims = radix_mir::tensor_type::tensor_literal_dims(output_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let expected: Vec<_> = plan
            .map
            .iter()
            .map(|&axis| plan.dims[axis as usize])
            .collect();
        if tensor_element_ty(output_ty, validation)? != element || dims != expected {
            return Err(PlanMappingError::mapping(
                "permute output binding disagrees with its result",
            ));
        }
    }
    finish_subchain_emission_signature(
        function,
        validation,
        outputs,
        &mut signature,
        &[operand],
        Some(source),
    )?;
    Ok(signature)
}

/// Build the recipe-only resources and launch geometry for a resolved `ABI` contract.
///
/// `contract` must have been resolved from `function` with the same validation arenas; this is
/// not an independent verifier of caller-supplied contract fields. Recipe operands lead the
/// storage inputs, followed by the primary output. Cross-slice data-flow parameters and extra
/// consumed outputs are deliberately omitted: they do not select the recipe. Source locals
/// are attached where recoverable, but names, builtin lists, and accumulation buffers remain
/// empty. A missing output source local is permitted when no supported forwarding shape exists.
///
/// Counts include batch axes, not just a single matrix tile. Literal matmul derives its output
/// count from the left count and trailing contraction dimensions; runtime matmul instead reads
/// the declared result type and appends axis-extent resources. Its dispatch remains the initial
/// `(0, 1, 1)` placeholder because launch-time shapes determine the actual grid. Other arms use
/// the resolved reduction, transpose, row, attention, or state-space geometry.
///
/// The result supplies facts to `CollectionKernelPlan::from_contract`; construction alone is
/// not a proof that a recipe constructor or emitter will accept it. Use
/// [`subchain_signature_for_emission`] when data-flow bindings are also required.
///
/// # Errors
/// Returns `PlanMappingError` for missing recipe calls or operand/local types, tensor/layout
/// failures, invalid checked extent products, or unavailable runtime-axis resource types.
///
/// # Panics
/// Malformed matmul calls with fewer than two arguments can panic in the operand reader. Literal
/// matmul output-count arithmetic assumes its result fits `u64`; overflow can panic when overflow
/// checks are enabled. Callers must provide validated arities and representable output counts.
pub fn contract_shape_signature(
    function: &MirFunction,
    contract: &CollectionOpContract,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelSignature, PlanMappingError> {
    let mut signature = MirKernelSignature {
        function: function.id,
        input: storage_input(0, MirType::semantic(TypeId(0)), 0),
        extra_inputs: Vec::new(),
        output: storage_output(1, MirType::semantic(TypeId(0)), 0),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 0, y: 1, z: 1 },
    };
    match *contract {
        CollectionOpContract::Reduction {
            length,
            workgroup_x,
            partials,
        } => {
            // Prefer mean, then max, then min over sum when those statement kinds coexist.
            // This is operand discovery, not permission to combine distinct live recipes;
            // the resolver must have rejected that mixture before reaching this builder.
            let mut reduce_op = MirCollectionOp::Sum;
            find_collection_call(function, |op, _, _| {
                match op {
                    MirCollectionOp::TensorMean => reduce_op = MirCollectionOp::TensorMean,
                    MirCollectionOp::TensorMax if reduce_op != MirCollectionOp::TensorMean => {
                        reduce_op = MirCollectionOp::TensorMax;
                    }
                    MirCollectionOp::TensorMin
                        if !matches!(
                            reduce_op,
                            MirCollectionOp::TensorMean | MirCollectionOp::TensorMax
                        ) =>
                    {
                        reduce_op = MirCollectionOp::TensorMin;
                    }
                    _ => {}
                }
                None::<()>
            });
            let operand_ty = recipe_operand_ty(function, reduce_op)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            signature.input = storage_input(0, element_ty, length);
            signature.output = storage_output(1, element_ty, partials);
            signature.output.source_local = recipe_destination_local_for(function, reduce_op);
            signature.workgroup = MirWorkgroupSize {
                x: workgroup_x,
                y: 1,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: length,
                y: 1,
                z: 1,
            };
        }
        CollectionOpContract::MatMul {
            dispatch:
                MatMulDispatch::Literal {
                    dispatch_x,
                    dispatch_y,
                },
        } => {
            let _shapes = kernel_matmul_shapes(function, validation)?.ok_or_else(|| {
                PlanMappingError::mapping("matmul subchain has no operand shapes")
            })?;
            let (left_ty, right_ty) = matmul_operand_tys(function)?;
            let return_ty = matmul_return_ty(function)?;
            // Mixed-precision products have distinct operand and result elements.
            // Preserve those typed facts in the recipe ABI, not the left element
            // for every binding: emitters declare buffers from these resources.
            let left_element_ty = tensor_element_ty(left_ty, validation)?;
            let right_element_ty = tensor_element_ty(right_ty, validation)?;
            let output_element_ty = radix_mir::abi::tensor_element_type(return_ty, validation)
                .ok_or_else(|| PlanMappingError::mapping("matmul result requires a tensor type"))?;
            // Count full batched buffers, not just trailing matrix axes: the recipe
            // constructor recovers each operand's batch count from these extents.
            signature.input = storage_input(
                0,
                left_element_ty,
                radix_mir::abi::device_view_element_count_allow_empty_or_runtime(
                    left_ty, validation,
                )?,
            );
            signature.extra_inputs.push(storage_input(
                1,
                right_element_ty,
                radix_mir::abi::device_view_element_count_allow_empty_or_runtime(
                    right_ty, validation,
                )?,
            ));
            signature.output = storage_output(
                2,
                output_element_ty,
                radix_mir::abi::device_view_element_count_allow_empty_or_runtime(
                    return_ty, validation,
                )?,
            );
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorMatMul);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::MATMUL_TILE,
                y: crate::kernel_plan::MATMUL_TILE,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: dispatch_x,
                y: dispatch_y,
                z: 1,
            };
        }
        CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        } => {
            // Dynamic operand axes travel as `TensorAxisExtent` resources after the output.
            // Each buffer independently keeps a literal count or the runtime marker; only
            // dynamic K need not make the output dynamic. Leave the grid for launch time.
            let (left_ty, right_ty) = matmul_operand_tys(function)?;
            let return_ty = matmul_return_ty(function)?;
            let left_element_ty = tensor_element_ty(left_ty, validation)?;
            let right_element_ty = tensor_element_ty(right_ty, validation)?;
            let output_element_ty = radix_mir::abi::tensor_element_type(return_ty, validation)
                .ok_or_else(|| PlanMappingError::mapping("matmul result requires a tensor type"))?;
            let left_dims = radix_mir::tensor_type::tensor_dims(left_ty, validation)
                .map_err(PlanMappingError::mapping)?;
            let right_dims = radix_mir::tensor_type::tensor_dims(right_ty, validation)
                .map_err(PlanMappingError::mapping)?;
            // Use the declared result's checked product rather than saturating M*N.
            // Saturation could hide invalid literal extents or manufacture the runtime
            // marker. Rank and batch-prefix agreement belong to contract resolution.
            signature.input = storage_input(
                0,
                left_element_ty,
                empty_runtime_dim_product(
                    &radix_mir::tensor_type::tensor_dims(left_ty, validation)
                        .map_err(PlanMappingError::mapping)?,
                )?,
            );
            signature.extra_inputs.push(storage_input(
                1,
                right_element_ty,
                empty_runtime_dim_product(
                    &radix_mir::tensor_type::tensor_dims(right_ty, validation)
                        .map_err(PlanMappingError::mapping)?,
                )?,
            ));
            signature.output = storage_output(
                2,
                output_element_ty,
                empty_runtime_dim_product(
                    &radix_mir::tensor_type::tensor_dims(return_ty, validation)
                        .map_err(PlanMappingError::mapping)?,
                )?,
            );
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorMatMul);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::MATMUL_TILE,
                y: crate::kernel_plan::MATMUL_TILE,
                z: 1,
            };
            // A resident transposed right operand binds the physical `[N, K]` source, so its
            // run-time axis channels name the source's axes in reversed order.
            let right_transposed =
                first_collection_call(function, |op| op == MirCollectionOp::TensorMatMul)
                    .and_then(|(call, _)| call.args.get(1))
                    .is_some_and(|right| {
                        radix_mir::resident_transpose::structural_resident_transposes(function)
                            .iter()
                            .any(|resident| resident.is_view_operand(right))
                    });
            radix_mir::abi::append_matmul_runtime_extent_resources(
                &mut signature,
                &left_dims,
                &right_dims,
                right_transposed,
                validation,
            )?;
        }
        CollectionOpContract::TransposeRuntime { .. } => {
            let operand_ty = recipe_operand_ty(function, MirCollectionOp::TensorTranspose)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let dims = radix_mir::tensor_type::tensor_dims(operand_ty, validation)
                .map_err(PlanMappingError::mapping)?;
            let count = empty_runtime_dim_product(&dims)?;
            signature.input = storage_input(0, element_ty, count);
            signature.output = storage_output(1, element_ty, count);
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorTranspose);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            let input_binding = signature.input.binding;
            radix_mir::abi::append_tensor_axis_extent_resources(
                &mut signature,
                &dims,
                input_binding,
                validation,
            )?;
        }
        CollectionOpContract::Transpose { m, n } => {
            let operand_ty = recipe_operand_ty(function, MirCollectionOp::TensorTranspose)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let count = empty_runtime_dim_product(&[
                radix_mir::tensor_type::Dim::Literal(m),
                radix_mir::tensor_type::Dim::Literal(n),
            ])?;
            signature.input = storage_input(0, element_ty, count);
            signature.output = storage_output(1, element_ty, count);
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorTranspose);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: count,
                y: 1,
                z: 1,
            };
        }
        // Retain batch extent so the recipe constructor can distinguish a batched resource
        // from one matrix with the same trailing axes.
        CollectionOpContract::BatchedTranspose { batch, m, n } => {
            let operand_ty = recipe_operand_ty(function, MirCollectionOp::TensorTranspose)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let count = empty_runtime_dim_product(&[
                radix_mir::tensor_type::Dim::Literal(batch),
                radix_mir::tensor_type::Dim::Literal(m),
                radix_mir::tensor_type::Dim::Literal(n),
            ])?;
            signature.input = storage_input(0, element_ty, count);
            signature.output = storage_output(1, element_ty, count);
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorTranspose);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: count,
                y: 1,
                z: 1,
            };
        }
        CollectionOpContract::QuantizedMatMul {
            dispatch_x,
            dispatch_y,
            m,
            k,
            n,
            ..
        } => {
            let left_ty = recipe_operand_ty(function, MirCollectionOp::TensorQuantizedMatMul)?;
            let element_ty = tensor_element_ty(left_ty, validation)?;
            signature.input =
                storage_input(0, element_ty, literal_dim_product_allow_empty(&[m, k])?);
            signature.extra_inputs.push(storage_input(
                1,
                element_ty,
                literal_dim_product_allow_empty(&[k, n])?,
            ));
            signature.output =
                storage_output(2, element_ty, literal_dim_product_allow_empty(&[m, n])?);
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorQuantizedMatMul);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::MATMUL_TILE,
                y: crate::kernel_plan::MATMUL_TILE,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: dispatch_x,
                y: dispatch_y,
                z: 1,
            };
        }
        CollectionOpContract::GroupedMatMul {
            dispatch_x,
            dispatch_y,
            m,
            k,
            n,
            groups,
            ..
        } => {
            let left_ty = recipe_operand_ty(function, MirCollectionOp::TensorGroupedMatMul)?;
            let element_ty = tensor_element_ty(left_ty, validation)?;
            signature.input =
                storage_input(0, element_ty, literal_dim_product_allow_empty(&[m, k])?);
            let empty = [groups, m, k, n].contains(&0);
            let (right_element, output_element) = if empty {
                let (call, _) = first_collection_call(function, |op| {
                    op == MirCollectionOp::TensorGroupedMatMul
                })
                .ok_or_else(|| PlanMappingError::mapping("missing grouped matmul call"))?;
                let right_ty = call
                    .args
                    .get(1)
                    .and_then(|arg| radix_mir::local_ty::operand_ty(function, arg))
                    .ok_or_else(|| {
                        PlanMappingError::mapping("missing grouped matmul right operand")
                    })?;
                (
                    empty_resource_element_ty(right_ty, validation)?,
                    empty_resource_element_ty(call.return_ty, validation)?,
                )
            } else {
                (element_ty, element_ty)
            };
            signature.extra_inputs.push(storage_input(
                1,
                right_element,
                literal_dim_product_allow_empty(&[groups, k, n])?,
            ));
            let output_dims = if empty {
                vec![groups, m, n]
            } else {
                vec![m, n]
            };
            signature.output = storage_output(
                2,
                output_element,
                literal_dim_product_allow_empty(&output_dims)?,
            );
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorGroupedMatMul);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::MATMUL_TILE,
                y: crate::kernel_plan::MATMUL_TILE,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: dispatch_x,
                y: dispatch_y,
                z: 1,
            };
        }
        // Cooperative rows need one workgroup each, not one invocation per output cell.
        // This recipe-only signature has no extra consumed outputs to cover.
        CollectionOpContract::RowReduction { rows, width } => {
            let op = find_collection_call(function, |op, _, _| {
                matches!(op, MirCollectionOp::TensorRmsNorm).then_some(op)
            })
            .unwrap_or(MirCollectionOp::TensorCausalMaskedSoftmax);
            let operand_ty = recipe_operand_ty(function, op)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let extent = literal_dim_product(&[rows, width])?;
            signature.input = storage_input(0, element_ty, extent);
            signature.output = storage_output(1, element_ty, extent);
            signature.output.source_local = recipe_destination_local_for(function, op);
            if op == MirCollectionOp::TensorRmsNorm {
                let gamma_local = rms_norm_gamma_local(function).ok_or_else(|| {
                    PlanMappingError::mapping(
                        "TensorRmsNorm gamma peer has no local in the subchain body",
                    )
                })?;
                let gamma_ty = function_local_ty(function, gamma_local)?;
                let (gamma_element_ty, gamma_count) =
                    data_flow_element_ty_and_count(gamma_ty, validation)?;
                signature.extra_inputs.push(storage_input_with_local(
                    1,
                    gamma_element_ty,
                    gamma_count,
                    gamma_local,
                ));
                signature.output.binding = 2;
            }
            let lanes = u64::from(crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            // 1D dispatch law: threads (rows workgroups × lanes).
            signature.dispatch_size = MirKernelDispatchSize {
                x: rows.saturating_mul(lanes),
                y: 1,
                z: 1,
            };
        }
        CollectionOpContract::BatchedAttention {
            kind,
            kv_heads,
            seq,
            head_dim,
            hidden,
            output_elements,
            ..
        } => {
            let op = MirCollectionOp::TensorBatchedAttention;
            let allow_empty =
                seq == 0 || kind == crate::kernel_plan::BatchedAttentionKind::ContextSequenceMajor;
            // Whole functions carry ABI-only output/dispatch params, while a
            // decomposed recipe subchain retains only the tensor locals read
            // by the batched call. Resolve the call operands directly so both
            // forms preserve every projection peer (cos/sin/bias included).
            let mut operands = recipe_operand_locals(function)?;
            if kind == crate::kernel_plan::BatchedAttentionKind::ContextSequenceMajor {
                attention_scale_inputs(function, &mut operands);
            }
            let first = operands.first().ok_or_else(|| {
                PlanMappingError::mapping(format!(
                    "batched attention function {} has no tensor operands",
                    function.id.0
                ))
            })?;
            // Only projection input row counts have a runtime-shaped batched-attention path.
            // All other attention data operands remain literal-only; the projection contract
            // separately checks rank two, the static hidden width, and the runtime output row.
            let runtime_projection = matches!(
                kind,
                crate::kernel_plan::BatchedAttentionKind::ProjectionQ
                    | crate::kernel_plan::BatchedAttentionKind::ProjectionK
                    | crate::kernel_plan::BatchedAttentionKind::ProjectionV
            );
            for (ordinal, &local) in operands.iter().enumerate() {
                let ty = function_local_ty(function, local)?;
                let Ok(dims) = radix_mir::tensor_type::tensor_dims(ty, validation) else {
                    // Scalar scale and cursor parameters are bound by value.
                    data_flow_count(ty, validation, allow_empty)?;
                    continue;
                };
                let runtime_projection_rows = runtime_projection
                    && ordinal == 0
                    && matches!(
                        dims.as_slice(),
                        [radix_mir::tensor_type::Dim::Runtime, radix_mir::tensor_type::Dim::Literal(width)]
                            if *width == hidden
                    );
                if !runtime_projection_rows
                    && kind != crate::kernel_plan::BatchedAttentionKind::ContextSequenceMajor
                {
                    radix_mir::tensor_type::tensor_literal_dims(ty, validation)
                        .map_err(PlanMappingError::mapping)?;
                }
            }
            let (element_ty, _) = data_flow_count(
                function_local_ty(function, *first)?,
                validation,
                allow_empty,
            )?;
            for (binding, local) in operands.iter().copied().enumerate() {
                let ty = function_local_ty(function, local)?;
                let (operand_ty, extent) = data_flow_count(ty, validation, allow_empty)?;
                if binding == 0 {
                    signature.input = storage_input_with_local(0, operand_ty, extent, local);
                } else {
                    let mut extra = storage_input_with_local(
                        u32::try_from(binding).unwrap_or(u32::MAX),
                        operand_ty,
                        extent,
                        local,
                    );
                    // Identify persistent K/V peers by the resolved head/width axes and a
                    // capacity axis distinct from the current sequence. These views can be
                    // updated by the shader, so their resource access must permit writes.
                    // A statically empty query cannot update the cache.
                    if seq != 0
                        && let Ok(dims) =
                            radix_mir::tensor_type::tensor_literal_dims(ty, validation)
                        && dims.len() == 3
                        && dims[0] == kv_heads
                        && dims[2] == head_dim
                        && dims[1] != seq
                    {
                        extra.access = MirKernelResourceAccess::ReadWrite;
                    }
                    signature.extra_inputs.push(extra);
                }
            }
            let output_element = if seq == 0
                && kind != crate::kernel_plan::BatchedAttentionKind::ContextSequenceMajor
            {
                let (call, _) = first_collection_call(function, |op| {
                    op == MirCollectionOp::TensorBatchedAttention
                })
                .ok_or_else(|| PlanMappingError::mapping("missing batched attention call"))?;
                empty_resource_element_ty(call.return_ty, validation)?
            } else {
                element_ty
            };
            signature.output = storage_output(
                u32::try_from(operands.len()).unwrap_or(u32::MAX),
                output_element,
                output_elements,
            );
            signature.output.source_local = recipe_destination_local_for(function, op);
            signature.workgroup = MirWorkgroupSize { x: 64, y: 1, z: 1 };
            signature.dispatch_size = MirKernelDispatchSize {
                x: output_elements,
                y: 1,
                z: 1,
            };
            for &local in &operands {
                let ty = function_local_ty(function, local)?;
                let Ok(dims) = radix_mir::tensor_type::tensor_dims(ty, validation) else {
                    continue;
                };
                let binding = signature
                    .resources()
                    .find(|resource| {
                        resource.kind == MirKernelResourceKind::StorageBuffer
                            && resource.source_local == Some(local)
                    })
                    .map(|resource| resource.binding)
                    .ok_or_else(|| {
                        PlanMappingError::mapping(
                            "batched attention operand has no storage binding",
                        )
                    })?;
                radix_mir::abi::append_tensor_axis_extent_resources(
                    &mut signature,
                    &dims,
                    binding,
                    validation,
                )
                .map_err(|error| PlanMappingError::mapping(error.message))?;
            }
            if signature
                .resources()
                .any(MirKernelResource::is_runtime_shaped)
            {
                crate::device_program_plans::append_runtime_extent_count_channel(
                    &mut signature,
                    validation,
                );
            }
        }
        CollectionOpContract::SsmConv1d {
            length, channels, ..
        } => {
            let operand_ty = recipe_operand_ty(function, MirCollectionOp::TensorSsmConv1d)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let extent = literal_dim_product_allow_empty(&[length, channels])?;
            signature.input = storage_input(0, element_ty, extent);
            if length == 0 || channels == 0 {
                let (call, _) =
                    first_collection_call(function, |op| op == MirCollectionOp::TensorSsmConv1d)
                        .ok_or_else(|| PlanMappingError::mapping("missing SSM convolution call"))?;
                let kernel = call
                    .args
                    .get(1)
                    .ok_or_else(|| PlanMappingError::mapping("missing SSM convolution kernel"))?;
                let kernel_ty =
                    radix_mir::local_ty::operand_ty(function, kernel).ok_or_else(|| {
                        PlanMappingError::mapping("SSM convolution kernel has no type")
                    })?;
                let kernel_dims =
                    radix_mir::tensor_type::tensor_literal_dims(kernel_ty, validation)
                        .map_err(PlanMappingError::mapping)?;
                let kernel_element = tensor_element_ty(kernel_ty, validation)?;
                let mut input = storage_input(
                    1,
                    kernel_element,
                    literal_dim_product_allow_empty(&kernel_dims)?,
                );
                input.source_local = radix_mir::read_analysis::operand_local(kernel);
                signature.extra_inputs.push(input);
            }
            let output_element = if length == 0 || channels == 0 {
                let (call, _) =
                    first_collection_call(function, |op| op == MirCollectionOp::TensorSsmConv1d)
                        .ok_or_else(|| PlanMappingError::mapping("missing SSM convolution call"))?;
                empty_resource_element_ty(call.return_ty, validation)?
            } else {
                element_ty
            };
            signature.output = storage_output(
                if length == 0 || channels == 0 { 2 } else { 1 },
                output_element,
                extent,
            );
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorSsmConv1d);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: extent,
                y: 1,
                z: 1,
            };
        }
        CollectionOpContract::SsmScan {
            length, state_dim, ..
        } => {
            let operand_ty = recipe_operand_ty(function, MirCollectionOp::TensorSsmScan)?;
            let element_ty = tensor_element_ty(operand_ty, validation)?;
            let extent = literal_dim_product_allow_empty(&[length, state_dim])?;
            signature.input = storage_input(0, element_ty, extent);
            let output_element = if length == 0 || state_dim == 0 {
                let (call, _) =
                    first_collection_call(function, |op| op == MirCollectionOp::TensorSsmScan)
                        .ok_or_else(|| PlanMappingError::mapping("missing SSM scan call"))?;
                empty_resource_element_ty(call.return_ty, validation)?
            } else {
                element_ty
            };
            signature.output = storage_output(1, output_element, extent);
            signature.output.source_local =
                recipe_destination_local_for(function, MirCollectionOp::TensorSsmScan);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            signature.dispatch_size = MirKernelDispatchSize {
                x: extent,
                y: 1,
                z: 1,
            };
        }
    }
    Ok(signature)
}

/// Build recipe resources for an op classified as a transformer recipe.
///
/// `op` must name the slice's unique recipe and use `validation`'s arenas. This path derives
/// shape/axis facts directly rather than requiring a `CollectionOpContract`; some admitted row
/// recipes also have a specialized `ABI` row-reduction contract, but it is not used here.
///
/// The primary input is binding zero. Extra recipe inputs precede the output: `RMSNorm`'s optional
/// local epsilon and mandatory gamma, `RoPE`'s explicit angle table, or gather's ID vector. Literal
/// epsilon/axis values remain plan facts. Most outputs retain the input element count; `SumAxis`
/// removes the reduced axis and attaches its producer-defined projection, while cross-entropy
/// returns one scalar. Gather uses the call's declared return dimensions and its first dimension
/// for the ID count.
///
/// Gather and the supported softmax/normalization row ops preserve runtime axes with the reserved
/// count marker; runtime row ops also append per-axis extent resources. Workgroup size is initially
/// `(1, 1, 1)` and `X` dispatch is the output count, possibly the runtime marker: launch consumers
/// must interpret it rather than treating it as a literal grid. Other transformer shapes must
/// resolve literally. Missing source identity is left as `None`, never guessed from buffer size.
///
/// # Errors
/// Returns `PlanMappingError` when shape/axis/constant constraints cannot be resolved, required
/// locals or tensor types are absent, gather's table is not rank two or its ID element is not
/// `u32`, resource types/layouts are unsupported, checked dimensions fail, or runtime-axis
/// resources cannot be represented. This builder does not prove full recipe admission.
///
/// # Panics
/// Shape readers index the first recipe argument directly. A matching call with no arguments
/// can panic; validated operand arity is a caller precondition.
pub fn transformer_shape_signature(
    function: &MirFunction,
    op: MirCollectionOp,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelSignature, PlanMappingError> {
    if crate::indexed::is_indexed_op(op) {
        return indexed_signature(function, op, validation, None);
    }
    // Scatter-add is the one transformer-shaped recipe with two read operands:
    // its ids input, updates extra input and result output are all resolved
    // from the call's own typed shapes.
    if op == MirCollectionOp::TensorScatterAdd {
        return scatter_add_shape_signature(function, validation);
    }
    if op == MirCollectionOp::TensorTopk {
        return topk_shape_signature(function, validation);
    }
    let runtime_rowop_dims = matches!(
        op,
        MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorLayerNorm
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
    )
    .then(|| radix_mir::abi::recipe_shape::transformer_recipe_shape_typed(function, validation, op))
    .flatten()
    .filter(|(dims, _)| {
        dims.iter()
            .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Runtime))
    });
    let (dims, axis) = if matches!(
        op,
        MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
    ) {
        // Gather plan facts support run-time dimensions; the signature uses
        // the typed table shape directly instead of the literal-only recipe
        // shape helper shared by the other transformer recipes.
        let operand_local = transformer_operand_local(function, op).ok_or_else(|| {
            PlanMappingError::mapping(
                "TensorGather operand has no local in the transformer signature",
            )
        })?;
        let operand_ty = radix_mir::local_ty::local_ty(function, operand_local)
            .ok_or_else(|| PlanMappingError::mapping("TensorGather operand has no local type"))?;
        let table_dims = radix_mir::tensor_type::tensor_dims(operand_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        if op == MirCollectionOp::TensorGather && table_dims.len() != 2 {
            return Err(PlanMappingError::mapping(
                "TensorGather table must have rank two",
            ));
        }
        (Vec::new(), 0)
    } else if let Some((_, axis)) = &runtime_rowop_dims {
        (Vec::new(), *axis)
    } else {
        radix_mir::abi::recipe_shape::transformer_recipe_shape(function, validation, op)
            .ok_or_else(|| {
                PlanMappingError::mapping(format!(
                    "transformer recipe {op:?} has no resolvable shape facts \
                 (axis/epsilon from the const operands, dims from the tensor types)"
                ))
            })?
    };
    let operand_local = transformer_operand_local(function, op).ok_or_else(|| {
        PlanMappingError::mapping(format!(
            "transformer recipe {op:?} operand has no local in the subchain body"
        ))
    })?;
    let operand_ty = radix_mir::local_ty::local_ty(function, operand_local).ok_or_else(|| {
        PlanMappingError::mapping(format!(
            "transformer recipe {op:?} operand has no local type"
        ))
    })?;
    let integer_cross_entropy = matches!(
        op,
        MirCollectionOp::TensorCruxEntropiaInteger | MirCollectionOp::TensorCruxEntropiaIntegerVjp
    );
    let input_count = if integer_cross_entropy {
        dims[0].checked_mul(dims[1]).ok_or_else(|| {
            PlanMappingError::mapping("integer cross-entropy element count overflows")
        })?
    } else if matches!(
        op,
        MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
    ) {
        let dims = radix_mir::tensor_type::tensor_dims(operand_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        empty_runtime_dim_product(&dims)?
    } else if runtime_rowop_dims.is_some() {
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    } else if matches!(
        op,
        MirCollectionOp::TensorLogSumExp
            | MirCollectionOp::TensorLogSumExpVjp
            | MirCollectionOp::TensorLayerNorm
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
    ) {
        empty_runtime_dim_product(
            &dims
                .iter()
                .copied()
                .map(radix_mir::tensor_type::Dim::Literal)
                .collect::<Vec<_>>(),
        )?
    } else {
        literal_dim_product(&dims)?
    };
    let output_count = if matches!(
        op,
        MirCollectionOp::TensorCruxEntropia | MirCollectionOp::TensorCruxEntropiaInteger
    ) {
        1
    } else if matches!(
        op,
        MirCollectionOp::TensorSumAxis | MirCollectionOp::TensorLogSumExp
    ) {
        let reduced_dims = dims
            .iter()
            .enumerate()
            .filter(|(index, _)| *index as u64 != axis)
            .map(|(_, &dim)| dim)
            .collect::<Vec<_>>();
        if op == MirCollectionOp::TensorLogSumExp {
            empty_runtime_dim_product(
                &reduced_dims
                    .iter()
                    .copied()
                    .map(radix_mir::tensor_type::Dim::Literal)
                    .collect::<Vec<_>>(),
            )?
        } else {
            literal_dim_product(&reduced_dims)?
        }
    } else if matches!(
        op,
        MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
    ) {
        // The row-gather result shape `[T, D]` is typed on the
        // statement; a run-time axis carries the launch-shaped marker.
        gather_return_count(function, validation)?
    } else {
        input_count
    };
    let element_ty = tensor_element_ty(operand_ty, validation)?;
    let mut signature = MirKernelSignature {
        function: function.id,
        input: storage_input(0, element_ty, input_count),
        extra_inputs: Vec::new(),
        output: storage_output(1, element_ty, output_count),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        // Begin with generic flat dispatch. Emission construction may later select
        // cooperative row geometry after it knows whether a folded output tail exists.
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: output_count,
            y: 1,
            z: 1,
        },
    };
    signature.input.source_local = Some(operand_local);
    signature.output.source_local = recipe_destination_local_for(function, op);
    if integer_cross_entropy {
        let (call, _) = first_collection_call(function, |found| found == op)
            .ok_or_else(|| PlanMappingError::mapping("missing integer cross-entropy call"))?;
        let output_element = if op == MirCollectionOp::TensorCruxEntropiaIntegerVjp {
            tensor_element_ty(call.return_ty, validation)?
        } else {
            call.return_ty
        };
        signature.output.element_ty = output_element;
        for (index, arg) in call.args.iter().enumerate().skip(1) {
            let local = radix_mir::read_analysis::operand_local(arg).ok_or_else(|| {
                PlanMappingError::mapping("integer cross-entropy operand has no local")
            })?;
            let ty = function_local_ty(function, local)?;
            let upstream =
                op == MirCollectionOp::TensorCruxEntropiaIntegerVjp && index + 1 == call.args.len();
            let (element, count) = if upstream {
                (ty, 1)
            } else {
                (tensor_element_ty(ty, validation)?, dims[0])
            };
            signature.extra_inputs.push(storage_input_with_local(
                index as u32,
                element,
                count,
                local,
            ));
        }
        signature.output.binding = call.args.len() as u32;
    }
    if op == MirCollectionOp::TensorLogSumExpVjp {
        let (call, _) = first_collection_call(function, |found| found == op)
            .ok_or_else(|| PlanMappingError::mapping("missing logsumexp VJP call"))?;
        let upstream = radix_mir::abi::recipe_shape::LogSumExpCall::of(op, &call.args)
            .and_then(|operands| operands.upstream)
            .and_then(radix_mir::read_analysis::operand_local)
            .ok_or_else(|| PlanMappingError::mapping("logsumexp VJP upstream has no local"))?;
        let upstream_ty = function_local_ty(function, upstream)?;
        let upstream_count = empty_runtime_dim_product(
            &radix_mir::tensor_type::tensor_dims(upstream_ty, validation)
                .map_err(PlanMappingError::mapping)?,
        )?;
        signature.extra_inputs.push(storage_input_with_local(
            1,
            element_ty,
            upstream_count,
            upstream,
        ));
        signature.output.binding = 2;
        signature.dispatch_size.x = upstream_count;
    }
    // Gamma and any local epsilon are data resources, not constants embedded in a plan.
    // Their stable ordering must agree with recipe lookup before generic data flow is added.
    if op == MirCollectionOp::TensorRmsNorm {
        bind_rms_norm_affine_resources(&mut signature, function, validation)?;
    }
    // RoPE's interleaved angle table is a caller-owned kernel resource. Bind
    // the exact fourth MIR operand; the planner and emitters must never scan
    // unrelated tensor parameters to discover a table.
    if op.is_rope() {
        let table_local = rope_table_local(function, op).ok_or_else(|| {
            PlanMappingError::mapping(
                "TensorRope table operand has no local in the transformer signature",
            )
        })?;
        let table_ty = function_local_ty(function, table_local)?;
        // The table's row and pair extents may be launch-bound, so its
        // element count follows the runtime-shaped marker.
        let (table_element_ty, _) = data_flow_count(table_ty, validation, true)?;
        let table_dims = radix_mir::tensor_type::tensor_dims(table_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let table_count = empty_runtime_dim_product(&table_dims)?;
        signature.extra_inputs.push(storage_input_with_local(
            1,
            table_element_ty,
            table_count,
            table_local,
        ));
        signature.output.binding = 2;
    }
    // Preserve the producer's addressing projection: equal flattened reduction counts
    // cannot tell consumers which axis was removed.
    if op == MirCollectionOp::TensorSumAxis {
        signature.output.reduced_projection =
            crate::kernel_plan::axis_reduction_projection(&dims, axis);
    }
    // Table dimensions do not give the number of requested rows. Use the typed gather
    // result for the ID-vector count; actual ID values remain runtime data.
    if matches!(
        op,
        MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
    ) {
        let ids_local = gather_ids_local(function).ok_or_else(|| {
            PlanMappingError::mapping(
                "row-gather recipe ids operand has no local in the subchain body",
            )
        })?;
        let ids_ty = radix_mir::local_ty::local_ty(function, ids_local).ok_or_else(|| {
            PlanMappingError::mapping("row-gather recipe ids operand has no local type")
        })?;
        let id_count = gather_id_count(function, validation)?;
        let id_element_ty = gather_ids_element_ty(ids_ty, validation)?;
        let ids_dims = radix_mir::tensor_type::tensor_dims(ids_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let ids_input = if ids_dims
            .iter()
            .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Runtime))
        {
            storage_input_with_local(1, id_element_ty, id_count, ids_local)
        } else {
            storage_input(1, id_element_ty, id_count)
        };
        signature.extra_inputs.push(ids_input);
        signature.output.binding = 2;
    }
    if let Some((dims, _)) = &runtime_rowop_dims {
        let input_binding = signature.input.binding;
        radix_mir::abi::append_tensor_axis_extent_resources(
            &mut signature,
            dims,
            input_binding,
            validation,
        )
        .map_err(|error| PlanMappingError::mapping(error.message))?;
    }
    Ok(signature)
}

/// Append `RMSNorm`'s local epsilon, if any, then its mandatory gamma resource.
///
/// A literal epsilon has no resource; a local epsilon occupies binding one and shifts gamma to
/// two. Otherwise gamma uses binding one. The output is moved after gamma. Gamma may have runtime
/// dimensions, whereas epsilon uses the literal/scalar count reader. Missing gamma/local types
/// or invalid resource types/counts return `PlanMappingError`; an error can leave partial mutation
/// of this construction-local signature, which callers discard.
fn bind_rms_norm_affine_resources(
    signature: &mut MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<(), PlanMappingError> {
    let epsilon_local = rms_norm_epsilon_local(function);
    if let Some(epsilon_local) = epsilon_local {
        let epsilon_ty = function_local_ty(function, epsilon_local)?;
        let (epsilon_element_ty, epsilon_count) =
            data_flow_element_ty_and_count(epsilon_ty, validation)?;
        signature.extra_inputs.push(storage_input_with_local(
            1,
            epsilon_element_ty,
            epsilon_count,
            epsilon_local,
        ));
    }
    let gamma_local = rms_norm_gamma_local(function).ok_or_else(|| {
        PlanMappingError::mapping(
            "TensorRmsNorm gamma peer has no local in the transformer signature",
        )
    })?;
    let gamma_ty = function_local_ty(function, gamma_local)?;
    let (gamma_element_ty, gamma_count) =
        data_flow_element_ty_and_count_or_runtime(gamma_ty, validation)?;
    let gamma_binding = if epsilon_local.is_some() { 2 } else { 1 };
    signature.extra_inputs.push(storage_input_with_local(
        gamma_binding,
        gamma_element_ty,
        gamma_count,
        gamma_local,
    ));
    signature.output.binding = gamma_binding + 1;
    Ok(())
}

/// Count axes with literal empty resources while retaining runtime extents.
fn empty_runtime_dim_product(
    dims: &[radix_mir::tensor_type::Dim],
) -> Result<u64, PlanMappingError> {
    if dims
        .iter()
        .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Runtime))
        && dims
            .iter()
            .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Literal(0)))
    {
        return Ok(radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT);
    }
    match radix_mir::tensor_type::dims_product_allow_empty(dims) {
        Ok(count) => Ok(count),
        Err(radix_mir::tensor_type::NON_LITERAL_DIM_MESSAGE) => {
            Ok(radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT)
        }
        Err(message) => Err(PlanMappingError::mapping(message)),
    }
}

/// Bind the explicit operands in contract order; the result has its own write binding.
fn indexed_signature(
    function: &MirFunction,
    op: MirCollectionOp,
    validation: &MirValidationContext<'_>,
    emission_outputs: Option<&[MirLocalId]>,
) -> Result<MirKernelSignature, PlanMappingError> {
    use crate::kernel_plan::IndexedCall;
    let bad_call = || PlanMappingError::mapping("invalid indexed gather or scatter operands");
    let (call, _) = first_collection_call(function, |found| found == op).ok_or_else(bad_call)?;
    let indexed = IndexedCall::read(call).ok_or_else(bad_call)?;
    indexed
        .plan(function, call.return_ty, validation)
        .ok_or_else(bad_call)?;
    let describe = |ty| {
        use radix_mir::tensor_type::{
            NON_LITERAL_DIM_MESSAGE, dims_product_allow_empty, tensor_dims,
        };
        let dims = tensor_dims(ty, validation).map_err(PlanMappingError::mapping)?;
        let count = match dims_product_allow_empty(&dims) {
            Ok(n) => n,
            Err(NON_LITERAL_DIM_MESSAGE) => radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            Err(message) => return Err(PlanMappingError::mapping(message)),
        };
        Ok((tensor_element_ty(ty, validation)?, dims, count))
    };
    let mut resources = Vec::new();
    let mut extents = Vec::new();
    for (binding, operand) in indexed.operands().enumerate() {
        let MirOperand::Place(place) = operand else {
            return Err(bad_call());
        };
        let MirPlaceBase::Local(local) = place.base else {
            return Err(bad_call());
        };
        if !place.projections.is_empty() {
            return Err(bad_call());
        }
        let (elem, dims, count) = describe(function_local_ty(function, local)?)?;
        let binding = binding as u32;
        if binding < 2 {
            extents.push((binding, dims));
        }
        resources.push(storage_input_with_local(binding, elem, count, local));
    }
    let (elem, _, count) = describe(call.return_ty)?;
    let mut output = storage_output(resources.len() as u32, elem, count);
    output.source_local = recipe_destination_local_for(function, op);
    if let Some(outputs) = emission_outputs
        && (outputs.len() > 1
            || outputs
                .first()
                .is_some_and(|local| Some(*local) != output.source_local))
    {
        return Err(PlanMappingError::mapping(
            "indexed recipe must expose exactly its own result",
        ));
    }
    let mut resources = resources.into_iter();
    let mut signature = MirKernelSignature {
        function: function.id,
        input: resources.next().ok_or_else(bad_call)?,
        extra_inputs: resources.collect(),
        output,
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: count,
            y: 1,
            z: 1,
        },
    };
    if emission_outputs.is_some() {
        for (binding, dims) in extents {
            radix_mir::abi::append_tensor_axis_extent_resources(
                &mut signature,
                &dims,
                binding,
                validation,
            )?;
        }
    }
    Ok(signature)
}

/// Build the recipe-only signature of an isolated scatter-add slice.
///
/// The IDs are the read input at binding 0, the update rows the read extra input at binding 1,
/// and the result the written output at binding 2, each carrying its source local. Counts are
/// the typed shapes' products, with the runtime-shaped marker for launch-bound extents; shape
/// laws and paired extents belong to recipe admission, not this reader.
pub(crate) fn scatter_add_shape_signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelSignature, PlanMappingError> {
    let Some((call, _)) =
        first_collection_call(function, |op| op == MirCollectionOp::TensorScatterAdd)
    else {
        return Err(PlanMappingError::mapping(
            "scatter-add statement not found in the subchain body",
        ));
    };
    let [ids_operand, updates_operand] = call.args.as_slice() else {
        return Err(PlanMappingError::mapping(
            "a scatter-add call with another arity",
        ));
    };
    let operand = |operand: &radix_mir::MirOperand| {
        radix_mir::read_analysis::operand_local(operand).ok_or_else(|| {
            PlanMappingError::mapping("scatter-add operand has no local in the subchain body")
        })
    };
    let ids_local = operand(ids_operand)?;
    let updates_local = operand(updates_operand)?;
    let counts = |ty| {
        let dims = radix_mir::tensor_type::tensor_dims(ty, validation)
            .map_err(PlanMappingError::mapping)?;
        empty_runtime_dim_product(&dims)
    };
    let ids_ty = function_local_ty(function, ids_local)?;
    let updates_ty = function_local_ty(function, updates_local)?;
    let ids_count = counts(ids_ty)?;
    let updates_count = counts(updates_ty)?;
    let result_count = counts(call.return_ty)?;
    let result_element_ty = tensor_element_ty(call.return_ty, validation)?;
    let mut output = storage_output(2, result_element_ty, result_count);
    output.source_local = recipe_destination_local_for(function, MirCollectionOp::TensorScatterAdd);
    Ok(MirKernelSignature {
        function: function.id,
        input: storage_input_with_local(
            0,
            tensor_element_ty(ids_ty, validation)?,
            ids_count,
            ids_local,
        ),
        extra_inputs: vec![storage_input_with_local(
            1,
            tensor_element_ty(updates_ty, validation)?,
            updates_count,
            updates_local,
        )],
        output,
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: result_count,
            y: 1,
            z: 1,
        },
    })
}

pub(crate) fn topk_shape_signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelSignature, PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |op| op == MirCollectionOp::TensorTopk)
    else {
        return Err(PlanMappingError::mapping(
            "TensorTopk statement not found in the subchain body",
        ));
    };
    let topk = radix_mir::abi::recipe_shape::TopkCall::of(&call.args)
        .ok_or_else(|| PlanMappingError::mapping("TensorTopk call operands are malformed"))?;
    let input_local = radix_mir::read_analysis::operand_local(topk.input).ok_or_else(|| {
        PlanMappingError::mapping("TensorTopk input operand has no local in the subchain body")
    })?;
    let input_ty = function_local_ty(function, input_local)?;
    let input_dims = radix_mir::tensor_type::tensor_dims(input_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    let input_count = empty_runtime_dim_product(&input_dims)?;
    let input_element_ty = tensor_element_ty(input_ty, validation)?;

    let radix_types::Type::Tuple(items) = validation.types.get(call.return_ty.semantic_id()) else {
        return Err(PlanMappingError::mapping(
            "TensorTopk return type must be a [values, indices] tuple",
        ));
    };
    let [values_ty_id, indices_ty_id] = items.as_slice() else {
        return Err(PlanMappingError::mapping(
            "TensorTopk return tuple must have exactly two tensor elements",
        ));
    };
    let values_ty = radix_mir::MirType::semantic(*values_ty_id);
    let indices_ty = radix_mir::MirType::semantic(*indices_ty_id);
    let values_dims = radix_mir::tensor_type::tensor_dims(values_ty, validation)
        .map_err(PlanMappingError::mapping)?;
    let output_count = empty_runtime_dim_product(&values_dims)?;
    let values_elem = tensor_element_ty(values_ty, validation)?;
    let indices_elem = tensor_element_ty(indices_ty, validation)?;

    let indices_only = crate::tensor_topk_recipe::returns_indices(function);
    let mut output = storage_output(
        1,
        if indices_only {
            indices_elem
        } else {
            values_elem
        },
        output_count,
    );
    output.source_local = recipe_destination_local_for(function, MirCollectionOp::TensorTopk);
    let extra_outputs = if indices_only {
        Vec::new()
    } else {
        vec![storage_output(2, indices_elem, output_count)]
    };
    Ok(MirKernelSignature {
        function: function.id,
        input: storage_input_with_local(0, input_element_ty, input_count, input_local),
        extra_inputs: Vec::new(),
        output,
        extra_outputs,
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: output_count,
            y: 1,
            z: 1,
        },
    })
}

/// Count the first gather call's declared return dimensions, allowing the runtime marker.
///
/// Missing/non-tensor return types and invalid literal products return `PlanMappingError`.
/// Rank and table/result compatibility are obligations of recipe admission, not this counter.
fn gather_return_count(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<u64, PlanMappingError> {
    let dims = gather_statement_return_dims(function, validation)?;
    empty_runtime_dim_product(&dims)
}

/// Read typed dimensions from the first gather runtime call's declared return type.
///
/// Returns `PlanMappingError` if no call exists or its result is not a supported tensor shape;
/// no rank or relationship to the table/ID vector is checked here.
fn gather_statement_return_dims(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Vec<radix_mir::tensor_type::Dim>, PlanMappingError> {
    let Some((call, _)) = first_collection_call(function, |op| {
        matches!(
            op,
            MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
        )
    }) else {
        return Err(PlanMappingError::mapping(
            "row-gather statement not found in the subchain body",
        ));
    };
    radix_mir::tensor_type::tensor_dims(call.return_ty, validation)
        .map_err(PlanMappingError::mapping)
}

/// Use the gather result's first dimension as the ID-vector length.
///
/// A runtime first axis yields the runtime-shaped marker. Missing calls, invalid tensor shape
/// facts, or an empty result shape return `PlanMappingError`. Recipe admission must establish
/// the expected `[rows, width]` result shape; this helper does not recheck its rank.
fn gather_id_count(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<u64, PlanMappingError> {
    let local = gather_ids_local(function)
        .ok_or_else(|| PlanMappingError::mapping("gather ids missing"))?;
    let ty = function_local_ty(function, local)?;
    let dims =
        radix_mir::tensor_type::tensor_dims(ty, validation).map_err(PlanMappingError::mapping)?;
    if dims.len() != 1 {
        return Err(PlanMappingError::mapping("gather ids must have rank one"));
    }
    empty_runtime_dim_product(&dims)
}

/// Require a tensor whose semantic element type is unsigned 32-bit `Numerus`.
///
/// Returns that element handle, or `PlanMappingError` for a non-tensor/different element type.
/// This helper does not check tensor rank or length; the gather recipe must establish the
/// rank-one ID-vector contract. ID values are runtime data, not statically inferred row indices.
fn gather_ids_element_ty(
    ids_ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<MirType, PlanMappingError> {
    let Type::Tensor(element, _) = validation.types.get(ids_ty.semantic_id()) else {
        return Err(PlanMappingError::mapping(
            "row-gather ids operand must be a tensor<u32, [n]>",
        ));
    };
    if !matches!(
        validation.types.get(*element),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32 | NumericWidth::I32)
    ) {
        return Err(PlanMappingError::mapping(
            "row-gather ids operand must be a tensor<u32, [n]>",
        ));
    }
    Ok(MirType::semantic(*element))
}

/// Read the base local of the first gather call's second argument (the ID vector).
///
/// `None` means no call, missing argument, or a non-local operand. Place projections are not
/// checked here; tensor shape and operand legality belong to the signature/recipe checks.
fn gather_ids_local(function: &MirFunction) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |op| {
        matches!(
            op,
            MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
        )
    })?;
    call.args
        .get(1)
        .and_then(radix_mir::read_analysis::operand_local)
}

/// Read the base local of the first scatter-add call's updates operand.
///
/// `None` covers an absent call, missing argument, or non-local operand.
fn scatter_add_updates_local(function: &MirFunction) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |op| op == MirCollectionOp::TensorScatterAdd)?;
    call.args
        .get(1)
        .and_then(radix_mir::read_analysis::operand_local)
}

/// Find the first local-place argument of the first call for `op`.
///
/// This is a base-local scan, not a tensor-type check: callers rely on the recipe's operand
/// convention to put its data tensor first. `None` means no call or no local-place argument;
/// constant, temporary, and value operands cannot supply a local identity through this helper.
fn transformer_operand_local(function: &MirFunction, op: MirCollectionOp) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |found| found == op)?;
    if matches!(
        op,
        MirCollectionOp::TensorLogSumExp | MirCollectionOp::TensorLogSumExpVjp
    ) {
        return radix_mir::read_analysis::operand_local(
            radix_mir::abi::recipe_shape::LogSumExpCall::of(op, &call.args)?.input,
        );
    }
    call.args
        .iter()
        .find_map(radix_mir::read_analysis::operand_local)
}

/// Read the base local of `RMSNorm`'s fourth argument, its affine gamma peer.
///
/// `None` covers an absent call, missing argument, or non-local operand. The helper does not
/// verify gamma's rank/type; binding resolves its type and recipe admission owns compatibility.
fn rms_norm_gamma_local(function: &MirFunction) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |op| op == MirCollectionOp::TensorRmsNorm)?;
    call.args
        .get(3)
        .and_then(radix_mir::read_analysis::operand_local)
}

/// Recognize `RMSNorm`'s third argument only when it is an unprojected local place.
///
/// A literal, temporary, value, projected place, missing argument, or absent call yields `None`.
/// This does not itself prove the local is a declared parameter or has an admitted scalar type.
fn rms_norm_epsilon_local(function: &MirFunction) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |op| op == MirCollectionOp::TensorRmsNorm)?;
    match call.args.get(2)? {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => Some(local),
            MirPlaceBase::Temp(_) => None,
        },
        _ => None,
    }
}

/// Read the base local of the requested `RoPE` call's fourth argument, after `[x, pos, dim]`.
///
/// The caller must select the intended `RoPE` op. `None` means no matching call, missing table
/// argument, or non-local operand; this helper checks neither projections nor table type/shape.
pub(super) fn rope_table_local(function: &MirFunction, op: MirCollectionOp) -> Option<MirLocalId> {
    let (call, _) = first_collection_call(function, |found| found == op)?;
    call.args
        .get(3)
        .and_then(radix_mir::read_analysis::operand_local)
}

/// Build a contract-recipe emission signature without original-function producer facts.
///
/// Starts with [`contract_shape_signature`], attaches recipe operand locals, and appends other
/// synthetic parameters in declaration order as read resources. A parameter already identified
/// as the primary output is not rebound as an input. Tensors use checked element counts or the
/// runtime-shaped marker; admitted scalars use one cell of their own type. `F64` scalars remain
/// unsupported on this data-flow path, even though the shared `ABI` can describe them.
///
/// `outputs` is ordered: its first entry conventionally names the recipe result, whose resource
/// is already derived from the call, and is not used to select or resize that primary output.
/// Only `outputs[1..]` become additional outputs, after the primary. An empty list therefore
/// still retains the recipe output. All local IDs must belong to `function`, with types in
/// `validation`; no source-local remapping occurs here.
///
/// Inputs precede outputs in the storage-buffer layout; recipe runtime-axis resources retain
/// the bindings assigned during base construction. Names and other recipe-only metadata remain
/// as provided by that base. For reduced inputs produced by another slice, use the source-aware
/// form so the consumer can carry the producer's reduced count and projection.
///
/// # Errors
/// Returns `PlanMappingError` for base-signature failures, missing/non-local recipe operands,
/// unsupported parameter/additional-output types, invalid extent products, or too many inputs.
///
/// # Panics
/// Inherits the validated-arity and representable literal matmul count requirements of
/// `contract_shape_signature`.
pub fn subchain_signature_for_emission(
    function: &MirFunction,
    contract: &CollectionOpContract,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
) -> Result<MirKernelSignature, PlanMappingError> {
    subchain_signature_for_emission_with_source(function, contract, validation, outputs, None)
}

/// Build a contract-recipe emission signature with optional original-function producer facts.
///
/// Has the input/output ordering and primary-output conventions of
/// [`subchain_signature_for_emission`]. `Some(source)` must be the original function with the
/// same local IDs and type arena as the slice. A directly recognized `SumAxis` destination used
/// as a data-flow parameter receives the producer's reduced count and addressing projection,
/// not the full keep-dims local type's product. No general alias or forwarding analysis is done
/// by this producer scan. `None`, or an unrecognized producer, keeps type-derived sizing.
///
/// # Errors
/// Returns the same `PlanMappingError` failures as `subchain_signature_for_emission`, plus invalid
/// checked reduced-dimension products discovered in `source`. No function or arena is mutated.
///
/// # Panics
/// Inherits the validated-arity and representable literal matmul count requirements of
/// `contract_shape_signature`.
pub fn subchain_signature_for_emission_with_source(
    function: &MirFunction,
    contract: &CollectionOpContract,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    source: Option<&MirFunction>,
) -> Result<MirKernelSignature, PlanMappingError> {
    recipe_subchain_signature(function, contract, validation, outputs, source, None)
}

pub(crate) fn recipe_subchain_signature(
    function: &MirFunction,
    contract: &CollectionOpContract,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    source: Option<&MirFunction>,
    right_view: Option<&crate::kernel_plan::MatMulRightView>,
) -> Result<MirKernelSignature, PlanMappingError> {
    let mut signature = contract_shape_signature(function, contract, validation)?;
    let empty_tagged = match contract {
        CollectionOpContract::GroupedMatMul {
            m, k, n, groups, ..
        } => [*m, *k, *n, *groups].contains(&0),
        CollectionOpContract::SsmConv1d {
            length, channels, ..
        } => *length == 0 || *channels == 0,
        CollectionOpContract::SsmScan {
            length, state_dim, ..
        } => *length == 0 || *state_dim == 0,
        _ => false,
    };
    let mut operands = recipe_operand_locals_with_right_source(
        function,
        right_view.map(|v| v.source),
        empty_tagged,
    )?;
    // A computed reduction operand is not a host buffer. Bind an actual
    // full-shape input instead; the lane prologue computes the operand.
    if matches!(contract, CollectionOpContract::Reduction { .. })
        && let Some(operand) = operands.first_mut()
        && !function.params.iter().any(|param| param.local == *operand)
    {
        let operand_ty = function_local_ty(function, *operand)?;
        let dims = radix_mir::tensor_type::tensor_dims(operand_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        // Choose a dependency of the operand, not merely an unrelated parameter
        // with the same shape. Walk whole-slot definitions backwards through the
        // slice, including temporary forwards. Value references are not traced by
        // this slot-level analysis; in that case fail closed.
        let mut live = vec![radix_mir::MirPlaceBase::Local(*operand)];
        for statement in function
            .blocks
            .iter()
            .rev()
            .flat_map(|block| block.statements.iter().rev())
        {
            if let Some(destination) =
                radix_mir::read_analysis::statement_destination_place(statement)
                && live.contains(&destination.base)
            {
                live.extend(radix_mir::read_analysis::statement_read_slots(statement));
            }
        }
        *operand = function
            .params
            .iter()
            .find(|param| {
                live.contains(&radix_mir::MirPlaceBase::Local(param.local))
                    && tensor_element_ty(param.ty, validation)
                        .is_ok_and(|ty| ty == signature.input.element_ty)
                    && radix_mir::tensor_type::tensor_dims(param.ty, validation)
                        .is_ok_and(|shape| shape == dims)
            })
            .map(|param| param.local)
            .ok_or_else(|| {
                PlanMappingError::mapping("computed reduction requires a full-shape tensor input")
            })?;
    }
    if matches!(
        contract,
        CollectionOpContract::BatchedAttention {
            kind: crate::kernel_plan::BatchedAttentionKind::ContextSequenceMajor,
            ..
        }
    ) {
        attention_scale_inputs(function, &mut operands);
    }
    if let Some(view) = right_view {
        let right = signature.extra_inputs.first_mut().ok_or_else(|| {
            PlanMappingError::mapping("a strided right operand without a storage binding")
        })?;
        right.element_count = view.backing_count().ok_or_else(|| {
            PlanMappingError::mapping(
                "a strided right operand with an unrepresentable backing size",
            )
        })?;
    }
    for (binding, local) in operands.iter().copied().enumerate() {
        if binding == 0 {
            signature.input.source_local = Some(local);
        } else if let Some(extra) = signature.extra_inputs.get_mut(binding - 1) {
            extra.source_local = Some(local);
        }
    }
    if matches!(contract, CollectionOpContract::Reduction { .. }) {
        let mut used: Vec<MirLocalId> = operands.clone();
        for extra in &signature.extra_inputs {
            if let Some(local) = extra.source_local {
                used.push(local);
            }
        }
        let mut params = function.params.iter().filter(|param| {
            radix_mir::tensor_type::tensor_dims(param.ty, validation).is_ok()
                && !used.contains(&param.local)
        });
        for extra in &mut signature.extra_inputs {
            if extra.source_local.is_none()
                && let Some(param) = params.next()
            {
                extra.source_local = Some(param.local);
            }
        }
    }
    // An operand read through a shaped widening binds its narrow source, and
    // the buffer carries that source's element: the product widens as it loads.
    if let Some((call, _)) = first_collection_call(function, is_contract_recipe_op) {
        for (binding, arg) in call.args.iter().take(operands.len()).enumerate() {
            let Some(source) = crate::product_recipe::widened_source(function, arg) else {
                continue;
            };
            let element_ty = tensor_element_ty(function_local_ty(function, source)?, validation)?;
            let resource = if binding == 0 {
                &mut signature.input
            } else {
                signature.extra_inputs.get_mut(binding - 1).ok_or_else(|| {
                    PlanMappingError::mapping("a widened operand without a storage binding")
                })?
            };
            resource.element_ty = element_ty;
        }
    }
    finish_subchain_emission_signature(
        function,
        validation,
        outputs,
        &mut signature,
        &operands,
        source,
    )?;
    if matches!(contract, CollectionOpContract::Reduction { .. })
        && let Some(&output) = outputs.first()
    {
        signature.output.source_local = Some(output);
    }
    Ok(signature)
}

/// Build a final slice's signature around its explicit output parameter, not a recipe local.
///
/// Use for a `KernelSubchain` with `output_param = Some(output_param)`. The synthetic function
/// must retain that parameter, its indexed stores, and trailing index parameters; the matching
/// interner supplies ABI builtin/name recognition. Whole-function ABI synthesis preserves these
/// relationships so a fused tail writes the host-visible output rather than a dead recipe result.
///
/// The synthesized output must identify `output_param`. If contract-recipe operand discovery
/// succeeds, corresponding leading input resources must match those locals in order. Discovery
/// failure skips that extra ordering check; the zipped comparison does not independently prove
/// that every recipe operand has a corresponding resource. This helper does not select a plan.
///
/// # Errors
/// Returns `PlanMappingError` wrapping an ABI synthesis error, or for an output-local mismatch
/// or mismatched leading recipe input. Inputs, arenas, and interner are not mutated.
pub fn explicit_output_subchain_signature(
    function: &MirFunction,
    output_param: MirLocalId,
    validation: &MirValidationContext<'_>,
    interner: &Interner,
) -> Result<MirKernelSignature, PlanMappingError> {
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        function, validation, interner,
    )
    .map_err(|error| PlanMappingError::mapping(error.message))?;
    if signature.output.source_local != Some(output_param) {
        return Err(PlanMappingError::mapping(format!(
            "subchain ABI synthesis did not bind the output parameter local {} as its output",
            output_param.0
        )));
    }
    if let Ok(operands) = recipe_operand_locals(function) {
        let inputs = std::iter::once(&signature.input).chain(signature.extra_inputs.iter());
        for (position, (operand, input)) in operands.iter().zip(inputs).enumerate() {
            if input.source_local != Some(*operand) {
                return Err(PlanMappingError::mapping(format!(
                    "subchain storing to its output parameter binds input {position} to a \
                     different local than recipe operand local {}; the recipe operands must \
                     lead the subchain's inputs",
                    operand.0
                )));
            }
        }
    }
    Ok(signature)
}

/// Build a two-parameter literal transpose slice around its explicit destination parameter.
///
/// The caller must supply a decomposed, write-only output slice. The output tensor type must
/// match the transpose result, or the transposed operand shape for a fused tail, and the sole
/// recipe operand must be the other parameter.
///
/// # Errors
/// Returns a mapping error for unsupported parameter shapes, mismatched types or an invalid
/// transpose contract.
pub fn explicit_transpose_subchain_signature(
    function: &MirFunction,
    output_param: MirLocalId,
    contract: &CollectionOpContract,
    validation: &MirValidationContext<'_>,
) -> Result<MirKernelSignature, PlanMappingError> {
    use radix_mir::MirParamMode;
    if !matches!(
        contract,
        CollectionOpContract::Transpose { .. } | CollectionOpContract::BatchedTranspose { .. }
    ) || function.params.len() != 2
        || function
            .params
            .iter()
            .filter(|param| param.mode == MirParamMode::MutRef)
            .count()
            != 1
        || function
            .params
            .iter()
            .any(|param| param.mode == MirParamMode::Lane)
    {
        return Err(PlanMappingError::mapping(
            "unsupported explicit transpose parameter shape",
        ));
    }
    let output = function
        .params
        .iter()
        .find(|param| param.local == output_param && param.mode == MirParamMode::MutRef)
        .ok_or_else(|| PlanMappingError::mapping("transpose output is not a mutable parameter"))?;
    if let Some(result) = recipe_destination_local_for(function, MirCollectionOp::TensorTranspose) {
        if function_local_ty(function, result)? != output.ty {
            return Err(PlanMappingError::mapping(
                "transpose output type differs from its result",
            ));
        }
    } else {
        // No destination identity can also mean a projected or missing destination. In all
        // such cases require an exact literal transposed shape, not just an equal element count.
        let input_ty = recipe_operand_ty(function, MirCollectionOp::TensorTranspose)?;
        let mut dims = radix_mir::tensor_type::tensor_dims(input_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let output_dims = radix_mir::tensor_type::tensor_dims(output.ty, validation)
            .map_err(PlanMappingError::mapping)?;
        if dims.len() < 2 || dims.iter().any(|dim| dim.literal().is_none()) {
            return Err(PlanMappingError::mapping(
                "transpose requires literal tensor dimensions",
            ));
        }
        let rank = dims.len();
        dims.swap(rank - 2, rank - 1);
        if dims != output_dims
            || tensor_element_ty(input_ty, validation)? != tensor_element_ty(output.ty, validation)?
        {
            return Err(PlanMappingError::mapping(
                "transpose output type differs from its result",
            ));
        }
    }
    let operands = recipe_operand_locals(function)?;
    if operands.len() != 1
        || !function
            .params
            .iter()
            .any(|param| param.local == operands[0] && param.mode != MirParamMode::MutRef)
    {
        return Err(PlanMappingError::mapping(
            "transpose input is not a distinct parameter",
        ));
    }
    let mut signature = contract_shape_signature(function, contract, validation)?;
    signature.input.source_local = Some(operands[0]);
    signature.output.source_local = Some(output_param);
    finish_subchain_emission_signature(function, validation, &[], &mut signature, &operands, None)?;
    Ok(signature)
}

/// Detect a runtime tensor axis on any non-vacuum parameter or listed output local.
///
/// Local IDs and type handles must use `function` and `validation`'s arenas. Empty `outputs`
/// means only parameters are inspected. Non-tensors, unresolvable shape facts, and missing
/// output locals contribute `false`, not diagnostics: this is a routing query, not validation.
/// The caller still needs a signature builder to refuse unsupported types or missing facts.
///
/// Device-program construction uses this to select the runtime-aware elementwise builder over
/// whole-function ABI synthesis for literal-sized elementwise slices.
pub fn subchain_has_runtime_shaped_buffer(
    function: &MirFunction,
    outputs: &[MirLocalId],
    validation: &MirValidationContext<'_>,
) -> bool {
    // Failed shape lookup is deliberately false here; the selected builder owns diagnostics.
    fn shape_has_runtime_dim(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
        radix_mir::tensor_type::tensor_dims(ty, validation).is_ok_and(|dims| {
            dims.iter()
                .any(|dim| matches!(dim, radix_mir::tensor_type::Dim::Runtime))
        })
    }
    function.params.iter().any(|param| {
        !radix_mir::abi::is_vacuum(param.ty, validation)
            && shape_has_runtime_dim(param.ty, validation)
    }) || outputs.iter().any(|&local| {
        function_local_ty(function, local).is_ok_and(|ty| shape_has_runtime_dim(ty, validation))
    })
}

/// Bind a runtime-capable elementwise slice's parameters and ordered consumed outputs.
///
/// `function` must already be classified as elementwise and share `validation`'s arenas. Every
/// non-vacuum parameter becomes a read storage input in declaration order, followed by the
/// nonempty `outputs` list as writes: first primary, then extra outputs. IDs are recorded as
/// source locals. Without a non-vacuum parameter the initial zero-count input placeholder
/// remains; this builder does not diagnose that case or validate the completed signature.
///
/// Tensors use checked literal products or `RUNTIME_SHAPED_ELEMENT_COUNT`; admitted scalars
/// use count one. Both workgroup and dispatch remain `(1, 1, 1)` placeholders, not static output
/// coverage. Called builtins are collected from the body; the builtin-input list remains empty.
///
/// If any buffer is runtime-shaped and `numerus<u32>` already exists in the type arena, a
/// count-one `RuntimeExtent` read resource follows the outputs. The host must bind the written
/// output's whole element count there for bounds guards. Missing `u32` leaves that channel
/// absent without an error here; consumers must reject an unbounded runtime surface. No type
/// is interned and no launch occurs.
///
/// # Errors
/// Returns `PlanMappingError` for an empty output list, missing output local types, unsupported
/// layouts/scalars (including F64), or invalid checked literal factors/products.
pub fn elementwise_subchain_signature_for_emission(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
) -> Result<MirKernelSignature, PlanMappingError> {
    elementwise_data_flow_signature(function, validation, outputs, false)
}

/// Empty disconnected tuple slots in the integer-loss companion still need buffer
/// identities, but their fills do no work. Do not let this tail refuse the entire
/// companion before the fused recipe can report its zero-total or bounds fault.
pub(crate) fn empty_cross_entropy_tail_signature(
    source: &MirFunction,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
) -> Option<Result<MirKernelSignature, String>> {
    if outputs.is_empty()
        || !outputs.iter().all(|&local| {
            function_local_ty(function, local)
                .ok()
                .and_then(|ty| radix_mir::tensor_type::tensor_literal_dims(ty, validation).ok())
                .is_some_and(|dims| dims.contains(&0))
        })
        || first_collection_call(function, |op| op == MirCollectionOp::TensorFill).is_none()
        || first_collection_call(source, |op| {
            op == MirCollectionOp::TensorCruxEntropiaIntegerVjp
        })
        .is_none()
    {
        return None;
    }
    Some(
        elementwise_data_flow_signature(function, validation, outputs, true).map_err(|e| e.message),
    )
}

fn elementwise_data_flow_signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    allow_empty: bool,
) -> Result<MirKernelSignature, PlanMappingError> {
    if outputs.is_empty() {
        return Err(PlanMappingError::mapping(
            "elementwise subchain signature requires at least one output local",
        ));
    }
    let mut signature = MirKernelSignature {
        function: function.id,
        input: storage_input(0, MirType::semantic(TypeId(0)), 0),
        extra_inputs: Vec::new(),
        output: storage_output(0, MirType::semantic(TypeId(0)), 0),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: radix_mir::abi::called_builtins_for_function(function),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut next_binding = 0u32;
    let mut bound_primary_input = false;
    let mut runtime_shaped = false;
    for param in &function.params {
        if radix_mir::abi::is_vacuum(param.ty, validation) {
            continue;
        }
        let (element_ty, count) = data_flow_count(param.ty, validation, allow_empty)?;
        runtime_shaped |= count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
        let resource = storage_input_with_local(next_binding, element_ty, count, param.local);
        if bound_primary_input {
            signature.extra_inputs.push(resource);
        } else {
            signature.input = resource;
            bound_primary_input = true;
        }
        next_binding = next_binding.saturating_add(1);
    }
    for (index, &local) in outputs.iter().enumerate() {
        let local_ty = function_local_ty(function, local)?;
        let (element_ty, count) = data_flow_count(local_ty, validation, allow_empty)?;
        runtime_shaped |= count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
        let resource = storage_output_with_local(next_binding, element_ty, count, local);
        if index == 0 {
            signature.output = resource;
        } else {
            signature.extra_outputs.push(resource);
        }
        next_binding = next_binding.saturating_add(1);
    }
    // A literal-shaped group dispatches one lane per element of its largest output, so a
    // smaller or scalar input (a broadcast) never sets the extent.
    if !runtime_shaped {
        let largest = std::iter::once(&signature.output)
            .chain(&signature.extra_outputs)
            .map(|output| output.element_count)
            .max()
            .unwrap_or(0);
        signature.dispatch_size = radix_mir::abi::dispatch_size_for_1d_elements(largest);
    }
    // Rounded-up workgroups need the host's actual element count for bounds guards, not
    // this signature's one-lane placeholder grid. The borrowed type table is frozen: a
    // missing count type stays absent for the consumer to diagnose, never interned here.
    if runtime_shaped
        && let Some(extent_ty) = validation
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::U32)
    {
        signature.extra_inputs.push(runtime_extent_count_resource(
            next_binding,
            MirType::semantic(extent_ty),
        ));
        next_binding = next_binding.saturating_add(1);
    }
    // Carry call-time axes for every dynamic tensor resource so a rank-one
    // bias can be indexed by its actual trailing width at launch.
    let mut dynamic_axes = Vec::new();
    for resource in signature.resources().filter(|resource| {
        resource.kind == MirKernelResourceKind::StorageBuffer && resource.source_local.is_some()
    }) {
        let Some(local) = resource.source_local else {
            continue;
        };
        let Ok(ty) = function_local_ty(function, local) else {
            continue;
        };
        let Ok(dims) = radix_mir::tensor_type::tensor_dims(ty, validation) else {
            continue;
        };
        for (axis, dim) in dims.iter().enumerate() {
            if matches!(dim, radix_mir::tensor_type::Dim::Runtime)
                && let Ok(axis) = u32::try_from(axis)
            {
                dynamic_axes.push((resource.binding, axis));
            }
        }
    }
    if !dynamic_axes.is_empty() {
        let extent_ty = validation
            .types
            .find_sized_numeric(Primitive::Int, NumericWidth::U32)
            .ok_or_else(|| {
                PlanMappingError::mapping(
                    "runtime elementwise tensor axes require an existing u32 extent carrier",
                )
            })?;
        for (tensor_binding, axis) in dynamic_axes {
            signature.extra_inputs.push(MirKernelResource {
                group: 0,
                binding: next_binding,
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
            next_binding = next_binding.saturating_add(1);
        }
    }
    Ok(signature)
}

/// The emission signature of an elementwise-only subchain (a body with no recipe op).
///
/// A literal-shaped group takes the whole-function return-buffer ABI, whose buffers all hold the
/// same number of elements. A run-time-shaped group cannot (that ABI sizes every buffer with the
/// literal device-view element count) and takes the data-flow signature, which binds the
/// run-time marker instead. With `broadcasts`, a group the return-buffer ABI refuses also takes
/// the data-flow signature: a group that broadcasts (a scalar or a smaller tensor into a larger
/// one, the tail `fill(z, dy / n)` of a backward body) reads each operand at its own extent.
/// Only a consumer that lowers such groups through KIR may ask for that.
///
/// # Errors
/// The message of the return-buffer ABI's refusal (or of the data-flow signature's, for a
/// run-time-shaped group).
pub fn elementwise_only_subchain_signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    interner: &Interner,
    outputs: &[MirLocalId],
    broadcasts: bool,
) -> Result<MirKernelSignature, String> {
    if subchain_has_runtime_shaped_buffer(function, outputs, validation) {
        return elementwise_subchain_signature_for_emission(function, validation, outputs)
            .map_err(|error| error.message);
    }
    match MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        function, validation, interner,
    ) {
        Ok(signature) => Ok(signature),
        Err(error) if broadcasts => {
            elementwise_subchain_signature_for_emission(function, validation, outputs)
                .map_err(|_| error.message)
        }
        Err(error) => Err(error.message),
    }
}

/// Append a host-bound whole-output element-count input to a runtime-shaped signature.
///
/// Returns `true` exactly when a count-one `u32` `RuntimeExtent` resource was appended to
/// `signature.extra_inputs`, after the current maximum binding (using saturating increment).
/// Returns `false` without mutation if no resource is runtime-shaped or the matching type
/// arena lacks `numerus<u32>`. It never interns the missing type or diagnoses that absence.
///
/// The count lets a consumer guard against the actual per-call output extent instead of the
/// one-lane placeholder dispatch. This helper does not select a launch size, populate the count,
/// or check whether a count channel already exists. Call it at most once for a signature that
/// needs one, and ensure binding-number space remains available.
pub fn append_runtime_extent_count_channel(
    signature: &mut MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> bool {
    if !signature
        .resources()
        .any(MirKernelResource::is_runtime_shaped)
    {
        return false;
    }
    let Some(extent_ty) = validation
        .types
        .find_sized_numeric(Primitive::Int, NumericWidth::U32)
    else {
        return false;
    };
    let binding = signature
        .resources()
        .map(|resource| resource.binding)
        .max()
        .map_or(0, |binding| binding.saturating_add(1));
    signature.extra_inputs.push(runtime_extent_count_resource(
        binding,
        MirType::semantic(extent_ty),
    ));
    true
}

/// Construct the group-zero, count-one runtime output-extent read channel at `binding`.
///
/// The caller must supply the arena's `u32` type. It is host-populated per call, not backed by a
/// MIR local, so source local/name and reduced projection remain absent.
fn runtime_extent_count_resource(binding: u32, element_ty: MirType) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::RuntimeExtent,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// Extend a transformer recipe's resources with a slice's emission data flow.
///
/// `op` must name the slice's unique transformer-classified recipe. Starts with
/// [`transformer_shape_signature`], attaches operand identities, and appends parameter resources
/// and additional consumed outputs. `outputs` follows the contract-recipe convention: its first
/// entry is not consulted to choose the already-derived primary output; an empty list keeps
/// that output. Other entries are sized from their local types, including runtime markers.
///
/// Dispatch `X` becomes the maximum output element count so a full-sized folded tail is not
/// limited to a reduced recipe output. Individual writes still need their own bounds guards.
/// For admitted literal rank-two `RMSNorm`/causal-softmax with no extra outputs, row-reduction
/// geometry replaces this union dispatch. This wrapper supplies no original-function reduction
/// facts; use the source-aware form for cross-slice keep-dims reads.
///
/// # Errors
/// Returns `PlanMappingError` for base recipe/shape failures, unsupported data-flow types or
/// checked counts, missing extra-output locals, too many inputs, or unavailable gather extents.
///
/// # Panics
/// Inherits `transformer_shape_signature`'s validated recipe-arity requirement.
pub fn transformer_subchain_signature_for_emission(
    function: &MirFunction,
    op: MirCollectionOp,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
) -> Result<MirKernelSignature, PlanMappingError> {
    transformer_subchain_signature_for_emission_with_source(function, op, validation, outputs, None)
}

/// Build a transformer emission signature with optional original-function reduction facts.
///
/// Shares the output ordering and dispatch rules of
/// [`transformer_subchain_signature_for_emission`]. `Some(source)` must retain the slice's
/// local IDs and type arena. Directly recognized `SumAxis` producers supply reduced counts and
/// projections to data-flow inputs; `None` or unrecognized producers keep type-derived sizing.
/// These facts distinguish reductions of equal-sized axes that element counts alone cannot.
///
/// Gather also appends table/ID runtime-axis resources after the data-flow outputs. The result
/// is a resource description, not proof of launch support or validation of all bindings.
///
/// # Errors
/// Returns the same `PlanMappingError` failures as the source-less form, plus invalid checked
/// reduced-dimension products discovered in `source`. No function or arena is modified.
///
/// # Panics
/// Inherits `transformer_shape_signature`'s validated recipe-arity requirement.
pub fn transformer_subchain_signature_for_emission_with_source(
    function: &MirFunction,
    op: MirCollectionOp,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    source: Option<&MirFunction>,
) -> Result<MirKernelSignature, PlanMappingError> {
    if crate::indexed::is_indexed_op(op) {
        return indexed_signature(function, op, validation, Some(outputs));
    }
    let mut signature = transformer_shape_signature(function, op, validation)?;
    let mut bound: Vec<MirLocalId> = Vec::new();
    if let Some(operand) = transformer_operand_local(function, op) {
        // Shape resolution names the logical recipe operand. A folded prefix can define that
        // local inside this very subchain; it is not a caller-provided buffer. Keep its shape
        // facts, but bind a real full-shape input and let the emitter compose the prefix at each
        // row load. Otherwise the unit gains an unwritten read resource and shifts every call
        // argument, including the explicit output, by one slot.
        let input = if function.params.iter().any(|param| param.local == operand) {
            operand
        } else {
            let operand_ty = function_local_ty(function, operand)?;
            let dims = radix_mir::tensor_type::tensor_dims(operand_ty, validation)
                .map_err(PlanMappingError::mapping)?;
            function
                .params
                .iter()
                .find(|param| {
                    Some(param.local) != signature.output.source_local
                        && tensor_element_ty(param.ty, validation)
                            .is_ok_and(|ty| ty == signature.input.element_ty)
                        && radix_mir::tensor_type::tensor_dims(param.ty, validation)
                            .is_ok_and(|shape| shape == dims)
                })
                .map(|param| param.local)
                .ok_or_else(|| {
                    PlanMappingError::mapping(format!(
                        "folded transformer recipe {op:?} requires a full-shape tensor input"
                    ))
                })?
        };
        signature.input.source_local = Some(input);
        bound.push(input);
    }
    if matches!(
        op,
        MirCollectionOp::TensorCruxEntropiaInteger
            | MirCollectionOp::TensorCruxEntropiaIntegerVjp
            | MirCollectionOp::TensorLogSumExpVjp
    ) {
        bound.extend(
            signature
                .extra_inputs
                .iter()
                .filter_map(|resource| resource.source_local),
        );
    }
    // The base recipe already owns the ID-vector slot. Record its local identity and
    // exclude it from generic data-flow discovery to avoid a second buffer for one input.
    if let Some(ids_local) = gather_ids_local(function) {
        if let Some(extra) = signature.extra_inputs.first_mut() {
            extra.source_local = Some(ids_local);
        }
        bound.push(ids_local);
    }
    // Scatter-add's updates operand is already the recipe-shaped signature's
    // extra input; exclude it from generic data-flow discovery so one operand
    // does not become two buffers.
    if op == MirCollectionOp::TensorScatterAdd
        && let Some(updates_local) = scatter_add_updates_local(function)
    {
        bound.push(updates_local);
    }
    // RMSNorm's gamma peer is likewise already a typed resource in the
    // transformer-shaped signature. Mark its local bound so the generic
    // data-flow tail does not append a duplicate gamma buffer after it.
    if let Some(gamma_local) = rms_norm_gamma_local(function) {
        bound.push(gamma_local);
    }
    // RoPE's table resource is already part of the recipe-shaped signature;
    // mark its explicit call operand bound so generic data-flow discovery does
    // not append a duplicate input.
    if op.is_rope()
        && let Some(table_local) = rope_table_local(function, op)
    {
        bound.push(table_local);
    }
    finish_subchain_emission_signature(
        function,
        validation,
        outputs,
        &mut signature,
        &bound,
        source,
    )?;
    // A run-time row-gather reads its table's and its ids vector's
    // launch-bound extents from `TensorAxisExtent` resources. The
    // whole-function ABI appends those slots; a subchain emission signature
    // must carry the same ones, or the emitted body reads an extent buffer
    // the header never declares.
    if matches!(
        op,
        MirCollectionOp::TensorGather | MirCollectionOp::TensorIndexedGather
    ) {
        let table_local = signature.input.source_local.ok_or_else(|| {
            PlanMappingError::mapping("TensorGather table has no local in the emission signature")
        })?;
        let table_ty = function_local_ty(function, table_local)?;
        let table_dims = radix_mir::tensor_type::tensor_dims(table_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let ids_local = gather_ids_local(function).ok_or_else(|| {
            PlanMappingError::mapping("row-gather ids operand has no local in the subchain body")
        })?;
        let ids_ty = function_local_ty(function, ids_local)?;
        let ids_dims = radix_mir::tensor_type::tensor_dims(ids_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let table_binding = signature.input.binding;
        let ids_binding = signature
            .extra_inputs
            .first()
            .map(|resource| resource.binding)
            .ok_or_else(|| PlanMappingError::mapping("row-gather ids binding is missing"))?;
        radix_mir::abi::append_gather_axis_extent_resources(
            &mut signature,
            &table_dims,
            &ids_dims,
            table_binding,
            ids_binding,
            validation,
        )?;
    }
    // The scatter-add validation stage compares ids against the result's row
    // extent and its accumulation stage walks the updates, so a launch-bound
    // plan needs the ids and result axis extents the whole-function ABI
    // appends.
    if op == MirCollectionOp::TensorScatterAdd {
        let ids_local = transformer_operand_local(function, op).ok_or_else(|| {
            PlanMappingError::mapping("scatter-add ids operand has no local in the subchain body")
        })?;
        let Some((call, _)) =
            first_collection_call(function, |op| op == MirCollectionOp::TensorScatterAdd)
        else {
            return Err(PlanMappingError::mapping(
                "scatter-add statement not found in the subchain body",
            ));
        };
        let ids_dims = radix_mir::tensor_type::tensor_dims(
            function_local_ty(function, ids_local)?,
            validation,
        )
        .map_err(PlanMappingError::mapping)?;
        let result_dims = radix_mir::tensor_type::tensor_dims(call.return_ty, validation)
            .map_err(PlanMappingError::mapping)?;
        let ids_binding = signature.input.binding;
        let output_binding = signature.output.binding;
        radix_mir::abi::append_tensor_axis_extent_resources(
            &mut signature,
            &ids_dims,
            ids_binding,
            validation,
        )?;
        radix_mir::abi::append_tensor_axis_extent_resources(
            &mut signature,
            &result_dims,
            output_binding,
            validation,
        )?;
    }
    // A reduced [2] result plus a folded [2,8] tail needs 16 flat invocations, not two.
    // Taking the maximum covers every output; consumers must still guard each write
    // against that output's own extent to protect the smaller recipe buffer.
    if op != MirCollectionOp::TensorLogSumExpVjp {
        apply_transformer_union_dispatch(&mut signature);
    }
    // Cooperative row dispatch is safe only without extra consumed outputs: a row grid
    // could under-cover a folded elementwise tail, which keeps the flat union geometry.
    if matches!(
        op,
        MirCollectionOp::TensorRmsNorm | MirCollectionOp::TensorCausalMaskedSoftmax
    ) && signature.extra_outputs.is_empty()
    {
        let admission = if op == MirCollectionOp::TensorRmsNorm {
            crate::kernel_plan::rmsnorm_row_reduction_admission
        } else {
            crate::kernel_plan::causal_softmax_row_reduction_admission
        };
        if let Some((dims, _)) =
            radix_mir::abi::recipe_shape::transformer_recipe_shape(function, validation, op)
            && dims.len() == 2
            && admission(dims[0], dims[1]).is_some()
        {
            let lanes = u64::from(crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X);
            signature.workgroup = MirWorkgroupSize {
                x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
                y: 1,
                z: 1,
            };
            // 1D dispatch law: threads (rows workgroups × lanes).
            signature.dispatch_size = MirKernelDispatchSize {
                x: dims[0].saturating_mul(lanes),
                y: 1,
                z: 1,
            };
        }
    }
    Ok(signature)
}

/// Use the maximum output element count for `X` dispatch without changing other geometry.
///
/// A folded full-shape tail must not inherit a smaller reduction-only extent. The emitter
/// must guard each output separately. Runtime markers remain markers under `max`, not literal
/// launch sizes; row-reduction admission may subsequently replace this generic dispatch.
fn apply_transformer_union_dispatch(signature: &mut MirKernelSignature) {
    let union = signature
        .output_resources()
        .fold(0u64, |acc, output| acc.max(output.element_count));
    signature.dispatch_size.x = union;
}

/// Append data-flow parameters, move the recipe output binding, then append extra outputs.
///
/// `bound` lists already-bound recipe locals; the primary output local is also excluded from
/// input discovery. Existing axis-extent resources are excluded from storage-input counting and
/// renumbered after the last output, keeping their order: the data-flow inputs and the moved
/// output take the bindings after the recipe's own operands, which an extent appended earlier
/// may already hold (a run-time `layer_norm`'s weight and bias did). `outputs[0]` is ignored
/// because the recipe owns the primary;
/// an empty list still keeps it. No binding-uniqueness validation occurs in this helper.
///
/// A matching original `source` supplies direct `SumAxis` producer counts/projections for
/// parameter inputs. Without a recognized producer, type-derived sizing is retained. Any
/// `PlanMappingError` can follow partial mutation of `signature`; callers propagate the error
/// and discard this construction-local value rather than using the partial resource list.
fn finish_subchain_emission_signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    outputs: &[MirLocalId],
    signature: &mut MirKernelSignature,
    bound: &[MirLocalId],
    source: Option<&MirFunction>,
) -> Result<(), PlanMappingError> {
    // Count data-flow operands and non-axis channels, but not tensor-axis metadata,
    // when locating the data-flow tail.
    let operand_inputs = signature
        .extra_inputs
        .iter()
        .filter(|resource| {
            !matches!(
                resource.kind,
                MirKernelResourceKind::TensorAxisExtent { .. }
            )
        })
        .count();
    let mut next_binding = 1u32
        + u32::try_from(operand_inputs).map_err(|_| {
            PlanMappingError::mapping("subchain signature has too many extra inputs")
        })?;
    for param in &function.params {
        if bound.contains(&param.local) {
            continue;
        }
        // An explicit destination parameter is already the recipe's output. Rebinding it
        // as an input would create a second role/binding for the same host-visible buffer.
        if signature.output.source_local == Some(param.local) {
            continue;
        }
        let (element_ty, count) = data_flow_element_ty_and_count_or_runtime(param.ty, validation)?;
        // The local type may retain full keep-dims shape while the producer wrote only
        // reduced cells. Consult the original body, since that producer is outside this
        // slice, and carry both its count and projection so buffer joins and reads agree.
        let projection = source
            .and_then(|source| sum_axis_destination_projection(source, param.local, validation));
        let count = if let Some(source) = source {
            sum_axis_destination_count(source, param.local, validation)?.unwrap_or(count)
        } else {
            count
        };
        let mut input = storage_input_with_local(next_binding, element_ty, count, param.local);
        input.reduced_projection = projection;
        signature.extra_inputs.push(input);
        next_binding = next_binding.saturating_add(1);
    }
    // Keep the recipe output first: downstream consumers use output-slot order to
    // identify folded results independently of resource binding numbers.
    signature.output.binding = next_binding;
    next_binding = next_binding.saturating_add(1);
    for &output in outputs.iter().skip(1) {
        let local_ty = function_local_ty(function, output)?;
        let (element_ty, count) = data_flow_element_ty_and_count_or_runtime(local_ty, validation)?;
        signature.extra_outputs.push(storage_output_with_local(
            next_binding,
            element_ty,
            count,
            output,
        ));
        next_binding = next_binding.saturating_add(1);
    }
    // Runtime-axis resources were attached to the recipe's initial input/output slots, before
    // data-flow peers were appended. Move the tensor-axis channels after the final storage
    // bindings so an affine peer cannot collide with an input extent or moved output.
    for resource in &mut signature.extra_inputs {
        if matches!(
            resource.kind,
            MirKernelResourceKind::TensorAxisExtent { .. }
        ) {
            resource.binding = next_binding;
            next_binding = next_binding.saturating_add(1);
        }
    }
    Ok(())
}

/// Count a recognized direct `SumAxis` destination after removing its reduced axis.
///
/// `Ok(None)` means no destination with resolvable literal shape and constant axis was found;
/// the caller keeps its type-derived count. A found shape uses the checked literal product,
/// including product one when reducing the only axis, and returns `PlanMappingError` on an
/// invalid product. Axis range is not validated by this scan.
fn sum_axis_destination_count(
    source: &MirFunction,
    local: MirLocalId,
    validation: &MirValidationContext<'_>,
) -> Result<Option<u64>, PlanMappingError> {
    let Some((dims, axis)) = sum_axis_destination_shape(source, local, validation) else {
        return Ok(None);
    };
    let reduced_dims = dims
        .iter()
        .enumerate()
        .filter(|(index, _)| *index as u64 != axis)
        .map(|(_, &dim)| dim)
        .collect::<Vec<_>>();
    Ok(Some(literal_dim_product(&reduced_dims)?))
}

/// Recover a direct `SumAxis` producer's axis extent and inner stride for reduced reads.
///
/// Counts alone cannot distinguish axis-zero and axis-one reductions of a square tensor.
/// `None` means no resolvable producer shape or no valid checked projection; callers must not
/// invent a projection from equal element counts. No forwarding aliases are followed here.
fn sum_axis_destination_projection(
    source: &MirFunction,
    local: MirLocalId,
    validation: &MirValidationContext<'_>,
) -> Option<radix_mir::abi::ReducedProjection> {
    let (dims, axis) = sum_axis_destination_shape(source, local, validation)?;
    crate::kernel_plan::axis_reduction_projection(&dims, axis)
}

/// Find literal operand dimensions and a constant axis for a direct `SumAxis` local destination.
///
/// Selection is in block/statement vector order. Destination matching compares the base local
/// only, without checking projections; temporary results and forwarding assignments are not
/// followed. Signed axes must convert to `u64`, but axis range is not checked here. `None` means
/// no matching call with resolvable operand dimensions and axis, including failed shape lookup.
fn sum_axis_destination_shape(
    source: &MirFunction,
    local: MirLocalId,
    validation: &MirValidationContext<'_>,
) -> Option<(Vec<u64>, u64)> {
    find_collection_call(source, |op, call, destination| {
        if op != MirCollectionOp::TensorSumAxis {
            return None;
        }
        let place = destination?;
        let MirPlaceBase::Local(dest_local) = place.base else {
            return None;
        };
        if dest_local != local {
            return None;
        }
        let operand = call.args.first()?;
        let operand_ty = radix_mir::local_ty::operand_ty(source, operand)?;
        let dims = radix_mir::tensor_type::tensor_literal_dims(operand_ty, validation).ok()?;
        let axis = match call.args.get(1)? {
            MirOperand::Constant(MirConstant::Int(axis)) => u64::try_from(*axis).ok()?,
            MirOperand::Constant(MirConstant::UInt(axis)) => *axis,
            _ => return None,
        };
        Some((dims, axis))
    })
}

/// Recover the first requested recipe call's output-local identity through short copy tails.
///
/// Folded elementwise prefixes are deliberately ignored: the output count describes the recipe,
/// not an earlier full-shape intermediate. A plain local destination supplies its identity. A
/// temporary destination is recognized only if the immediately following statement in the same
/// block copies that exact temporary operand into an unprojected local.
///
/// One further plain-local copy into a declared parameter, including a projected destination,
/// changes the identity to that host-visible parameter. This is adjacency-based recognition,
/// not general alias, dominance, or data-flow analysis. `None` covers missing calls/destinations,
/// projected initial destinations, or temporaries without the required forward. The caller
/// then leaves the resource's local identity absent rather than fabricating a buffer origin.
fn recipe_destination_local_for(function: &MirFunction, op: MirCollectionOp) -> Option<MirLocalId> {
    let (block_index, statement_index, destination) = 'found: {
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if radix_mir::collection_ops::statement_collection_op(statement) != Some(op) {
                    continue;
                }
                let MirStatementKind::RuntimeCall { destination, .. } = &statement.kind else {
                    continue;
                };
                break 'found (block_index, statement_index, destination.as_ref());
            }
        }
        return None;
    };
    let place = destination?;
    if !place.projections.is_empty() {
        return None;
    }
    let (mut identity, cursor) = match place.base {
        MirPlaceBase::Local(local) => (local, statement_index),
        MirPlaceBase::Temp(temp) => {
            // The assign-then-use forward: the next statement copies the
            // recipe's result temp into the declared stage local.
            let next = function
                .blocks
                .get(block_index)?
                .statements
                .get(statement_index + 1)?;
            let MirStatementKind::Assign { place, value } = &next.kind else {
                return None;
            };
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            if !place.projections.is_empty() {
                return None;
            }
            let MirValueKind::Operand(MirOperand::Temp(forwarded_temp)) = &value.kind else {
                return None;
            };
            if *forwarded_temp != temp {
                return None;
            }
            (local, statement_index + 1)
        }
    };
    // The mut-out tail: one plain copy of the identity into a declared
    // param (projected or not) is the recipe's host-visible output buffer
    // (`out ⇇ a.matmul(b)` forwards to the param directly;
    // `let total ← a.sum(); out[0] ← total` forwards through the stage
    // local). The param — not the intermediate local — is what the ABI
    // output resource binds, so the emitters' output-write suppression laws
    // key on it.
    if let Some(next) = function
        .blocks
        .get(block_index)
        .and_then(|block| block.statements.get(cursor + 1))
    {
        let MirStatementKind::Assign { place, value } = &next.kind else {
            return Some(identity);
        };
        let MirValueKind::Operand(MirOperand::Place(source)) = &value.kind else {
            return Some(identity);
        };
        if !source.projections.is_empty() {
            return Some(identity);
        }
        let MirPlaceBase::Local(source_local) = source.base else {
            return Some(identity);
        };
        if source_local != identity {
            return Some(identity);
        }
        if let MirPlaceBase::Local(param_local) = place.base
            && function
                .params
                .iter()
                .any(|param| param.local == param_local)
        {
            identity = param_local;
        }
    }
    Some(identity)
}

/// Test whether the first recognized recipe's short-copy output identity is `param`.
///
/// Uses `recipe_destination_local_for`, including a direct destination, temporary-to-local
/// forward, and the optional next copy into a parameter. It can therefore recognize a stage
/// local followed immediately by a parameter copy, but not an arbitrary fused computation or
/// longer copy chain. Missing recipe/identity returns `false`; no parameter membership check
/// is made on the queried ID itself. Decomposition uses this to avoid unnecessary explicit-
/// output ABI synthesis when the recipe output already identifies the output parameter.
pub(crate) fn recipe_result_is_param(function: &MirFunction, param: MirLocalId) -> bool {
    let recipe_op = find_collection_call(function, |op, _, _| is_recipe_op(op).then_some(op));
    recipe_op.is_some_and(|op| recipe_destination_local_for(function, op) == Some(param))
}

// A fused scale may be computed inside the kernel. Bind its input parameters,
// not the local that is produced by that computation.
fn attention_scale_inputs(function: &MirFunction, operands: &mut Vec<MirLocalId>) {
    let Some(block) = function.blocks.first() else {
        return;
    };
    let Some((index, call)) = block
        .statements
        .iter()
        .enumerate()
        .find_map(|(index, statement)| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic
                    == MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention) =>
            {
                Some((index, call))
            }
            _ => None,
        })
    else {
        return;
    };
    let kind_index = call.args.len().saturating_sub(6);
    let scale_index = if kind_index == 5 { 4 } else { 3 };
    let Some(scale) = call.args.get(scale_index) else {
        return;
    };
    fn inputs(
        operand: &MirOperand,
        statements: &[radix_mir::MirStatement],
        result: &mut Vec<MirLocalId>,
        budget: &mut usize,
    ) {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let place = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
            MirOperand::Temp(temp) => radix_mir::MirPlace::temp(*temp),
            _ => return,
        };
        if let Some((index, value)) =
            statements
                .iter()
                .enumerate()
                .rev()
                .find_map(|(index, statement)| match &statement.kind {
                    MirStatementKind::Assign {
                        place: target,
                        value,
                    } if *target == place => Some((index, value)),
                    _ => None,
                })
        {
            match &value.kind {
                radix_mir::MirValueKind::Operand(value)
                | radix_mir::MirValueKind::Unary { operand: value, .. } => {
                    inputs(value, &statements[..index], result, budget)
                }
                radix_mir::MirValueKind::Binary { lhs, rhs, .. } => {
                    inputs(lhs, &statements[..index], result, budget);
                    inputs(rhs, &statements[..index], result, budget);
                }
                _ => {}
            }
        } else if let radix_mir::MirPlaceBase::Local(local) = place.base
            && !result.contains(&local)
        {
            result.push(local);
        }
    }
    let mut inputs_found = Vec::new();
    let mut budget = 256;
    inputs(
        scale,
        &block.statements[..index],
        &mut inputs_found,
        &mut budget,
    );
    if budget == 0 {
        return;
    }
    if let Some(local) = radix_mir::read_analysis::operand_local(scale) {
        operands.retain(|value| {
            *value != local
                || call.args[..scale_index]
                    .iter()
                    .any(|arg| radix_mir::read_analysis::operand_local(arg) == Some(local))
        });
    }
    for local in inputs_found {
        if !operands.contains(&local) {
            operands.push(local);
        }
    }
}

/// Read local-place operands of the first contract-classified recipe in operand order.
///
/// Empty grouped matmul and SSM omit their trailing layout tag. Batched attention strips
/// its trailing kind/axis metadata and, for the recognized forms, the preceding layout or scale
/// constant. Numeric kind decoding follows the existing MIR call convention; it is not tensor
/// shape validation. Constants, temporaries, and value `IDs` inside the retained operand prefix
/// return `PlanMappingError`, as does an absent recipe. Place projections are not rejected.
/// An empty retained prefix returns an empty vector; callers needing an operand must check it.
fn recipe_operand_locals(function: &MirFunction) -> Result<Vec<MirLocalId>, PlanMappingError> {
    recipe_operand_locals_with_right_source(function, None, false)
}

fn recipe_operand_locals_with_right_source(
    function: &MirFunction,
    right_source: Option<MirLocalId>,
    empty_tagged: bool,
) -> Result<Vec<MirLocalId>, PlanMappingError> {
    // Bind the contract recipe's operands, not the first collection statement.
    // Decomposition folds a leading elementwise op into the adjacent recipe
    // subchain; those prefix operands are data-flow inputs, not the recipe.
    let Some((call, _)) = first_collection_call(function, is_contract_recipe_op) else {
        return row_reduction_recipe_locals(function);
    };
    let operand_end = if matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)
    ) {
        let axes_base = call.args.len().saturating_sub(5);
        let kind_index = axes_base.saturating_sub(1);
        let kind = match call.args.get(kind_index) {
            Some(MirOperand::Constant(MirConstant::Int(value))) => *value,
            Some(MirOperand::Constant(MirConstant::UInt(value))) => {
                i64::try_from(*value).unwrap_or(-1)
            }
            _ => -1,
        };
        // Projection layout is the const immediately before the kind, while
        // scores carry a scale const there. Fused CausalAttention reuses the
        // context kind with three tensor operands plus a scale const before
        // the kind so the established wire shape stays unchanged.
        if matches!(kind, 0 | 1 | 2 | 3 | 6 | 7)
            || (kind == 5
                && matches!(
                    call.args.get(kind_index.saturating_sub(1)),
                    Some(MirOperand::Constant(MirConstant::Float(_)))
                ))
        {
            kind_index.saturating_sub(1)
        } else {
            kind_index
        }
    } else if empty_tagged
        && matches!(
            call.intrinsic,
            MirIntrinsic::Collection(
                MirCollectionOp::TensorGroupedMatMul
                    | MirCollectionOp::TensorSsmConv1d
                    | MirCollectionOp::TensorSsmScan
            )
        )
    {
        // The layout tag is contract metadata, not a storage operand.
        call.args.len().saturating_sub(1)
    } else {
        call.args.len()
    };
    if matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)
    ) {
        let kind_index = call.args.len().saturating_sub(6);
        if matches!(
            call.args.get(kind_index),
            Some(MirOperand::Constant(
                MirConstant::Int(5) | MirConstant::UInt(5)
            ))
        ) {
            let mut locals = Vec::new();
            for arg in &call.args[..kind_index] {
                if let Some(local) = radix_mir::read_analysis::operand_local(arg)
                    && !locals.contains(&local)
                {
                    locals.push(local);
                }
            }
            return Ok(locals);
        }
    }
    // A resident transposed view binds its source parameter: the product reads that physical
    // buffer out-major, and the view itself has no storage.
    let residents = radix_mir::resident_transpose::structural_resident_transposes(function);
    // A shaped widening of a buffer (`src ↠ f32`) binds that narrow source:
    // the product reads it and widens in the fragment load.
    call.args
        .get(..operand_end)
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(index, arg)| {
            if index == 1
                && let Some(source) = right_source
            {
                return Ok(source);
            }
            // A widening resolves first, through a resident view of the widened
            // buffer as directly: the product binds the narrow source.
            if let Some(source) = crate::product_recipe::widened_source(function, arg) {
                return Ok(source);
            }
            if let Some(resident) = residents
                .iter()
                .find(|resident| resident.is_view_operand(arg))
            {
                return Ok(resident.source);
            }
            radix_mir::read_analysis::operand_local(arg).ok_or_else(|| {
                PlanMappingError::mapping("recipe operand must reference a tensor local")
            })
        })
        .collect()
}

/// Read the operands an `RMSNorm` under the `RowReduction` contract binds, in binding order: the
/// rows, then gamma.
///
/// `RMSNorm` is a transformer recipe that a literal shape admits to the one-workgroup-per-row
/// contract (`contract_shape_signature` binds the rows at zero and gamma at one), so a subchain
/// holding it has no contract-shaped recipe for [`recipe_operand_locals`] to find. Its axis and
/// epsilon are constants, not buffers.
fn row_reduction_recipe_locals(
    function: &MirFunction,
) -> Result<Vec<MirLocalId>, PlanMappingError> {
    let rows = transformer_operand_local(function, MirCollectionOp::TensorRmsNorm)
        .ok_or_else(|| PlanMappingError::mapping("subchain body has no recipe statement"))?;
    let gamma = rms_norm_gamma_local(function).ok_or_else(|| {
        PlanMappingError::mapping("TensorRmsNorm gamma peer has no local in the subchain body")
    })?;
    Ok(vec![rows, gamma])
}

/// Construct a storage input whose buffer identity is the supplied function-local ID.
///
/// Preserves the count/type/binding contract of `storage_input`; names and projections stay
/// absent. The caller must use the same local namespace as the signature's function.
fn storage_input_with_local(
    binding: u32,
    element_ty: MirType,
    count: u64,
    local: MirLocalId,
) -> MirKernelResource {
    let mut resource = storage_input(binding, element_ty, count);
    resource.source_local = Some(local);
    resource
}

/// Construct a write resource for an additional consumed output local.
///
/// Uses group zero and the supplied element count/binding, with `source_local = Some(local)`.
/// Type/count validity, binding uniqueness, and the function-local ID namespace are caller
/// obligations; source name and reduced projection remain absent.
fn storage_output_with_local(
    binding: u32,
    element_ty: MirType,
    count: u64,
    local: MirLocalId,
) -> MirKernelResource {
    let mut resource = storage_output(binding, element_ty, count);
    resource.source_local = Some(local);
    resource
}

/// Resolve a signature local's MIR type, preferring parameters over declared locals.
///
/// The returned handle uses the function's type arena; no layout or tensor-kind check occurs.
/// Temporaries are a separate namespace and cannot be queried here.
///
/// # Errors
/// Returns `PlanMappingError` when `local` is neither a parameter nor a declared local. The
/// error names an output local even when this shared reader is used to size an input peer.
pub(super) fn function_local_ty(
    function: &MirFunction,
    local: MirLocalId,
) -> Result<MirType, PlanMappingError> {
    radix_mir::local_ty::local_ty(function, local).ok_or_else(|| {
        PlanMappingError::mapping(format!(
            "subchain output local {local:?} has no type in the subchain body"
        ))
    })
}
