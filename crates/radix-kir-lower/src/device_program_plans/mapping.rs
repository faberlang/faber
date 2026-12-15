//! Whole-function kernel-plan resolution: the typed op scan that decides the
//! single [`CollectionKernelPlan`] a kernel function carries.
//!
//! Ownership: re-derive a kernel's plan from the function body's typed
//! facts — the complete collection-op set, the ABI dispatch contract, the
//! matmul operand shapes, a declared distributed-sum declaration, the scan
//! node — and map one op under its resolved contract onto the closed recipe
//! set. The op classification lives in `recipes.rs`; the same scan for a
//! decomposition subchain lives in `subchain_resolution.rs`; the closed
//! recipe constructors live in `crate::kernel_plan`.
//!
//! Boundary: input is a validated MIR kernel function, its ABI
//! [`MirKernelSignature`], and the [`MirValidationContext`] arenas; output
//! is `Some(plan)` for a recipe-bearing body, `None` for a body whose plan
//! the caller derives elsewhere (elementwise-only, lane-form,
//! single-lane), or a typed [`PlanMappingError`].
//!
//! Invariants: one kernel carries at most one recipe, and the plan is
//! decided by the body's complete op set — never by the first matching
//! statement. A recipe op with no resolvable contract, plan, or shapes is
//! an error, never a silent [`CollectionKernelPlan::Elementwise`] floor:
//! elementwise is a decision this scan itself makes, and only for a body
//! with no recipe op.
//!
//! Failure policy: fail closed, diagnostics only. Nothing here reads files,
//! launches tools, or mutates the function, signature, or arenas. A body
//! that mixes distinct recipes is an error at this level; the decomposition
//! pass (`crate::kernel_decomposition::decompose_kernel_function`) is the
//! path that splits it into single-recipe subchain kernels.

use super::{
    PlanMappingError, is_contract_recipe_op, is_elementwise_collection_op,
    is_transformer_recipe_op, kernel_matmul_shapes, scan_plan,
};
use crate::kernel_plan::{CollectionKernelPlan, MatMulShapes};
use radix_mir::abi::{
    CollectionOpContract, DEFAULT_STORAGE_BUFFER_LIMIT, MatMulDispatch, MirKernelResourceKind,
    MirKernelSignature, StorageBufferLimitRecord, collection_op_contract,
    storage_buffer_limit_error,
};
use radix_mir::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlaceBase,
    MirRuntimeCall, MirStatementKind, MirValidationContext,
};

// ---------------------------------------------------------------------------
// PLAN MAPPING
// ---------------------------------------------------------------------------

/// The typed `MirCollectionOp` → `CollectionKernelPlan` mapping for one op
/// under its resolved dispatch contract, through the shared plan pass
/// ([`CollectionKernelPlan::from_contract`]).
///
/// Fail-closed: an op that has no recipe under the resolved contract is a
/// [`PlanMappingError`], never a silent
/// [`CollectionKernelPlan::Elementwise`] floor. Elementwise kernels are
/// decided by the function-level scan ([`kernel_plan_for_function`]) from
/// the body's complete op set; this op-level mapping admits recipe ops only
/// — an elementwise op under a recipe contract is a dispatch/op mismatch
/// and fails closed here too.
///
/// The caller must already hold the resolved [`CollectionOpContract`] (the
/// sibling of the plan pass; `abi::collection_op_contract`) and, for a
/// `TensorMatMul` op, the exact operand shapes `(M, K, N)`; the contract
/// stops at the tile grid, the recipe needs the exact dims.
///
/// # Errors
/// Returns [`PlanMappingError`] when the op has no recipe under the resolved
/// contract (unplannable collection op, or an elementwise op under a recipe
/// contract).
pub fn plan_for_collection_op(
    signature: &MirKernelSignature,
    contract: &CollectionOpContract,
    op: MirCollectionOp,
    matmul_shapes: Option<MatMulShapes>,
) -> Result<CollectionKernelPlan, PlanMappingError> {
    CollectionKernelPlan::from_contract(signature, contract, op, matmul_shapes).map_or_else(
        || {
            Err(PlanMappingError::mapping(format!(
                "collection op {op:?} has no kernel plan under the resolved {contract:?} contract \
                     (no recipe; elementwise kernels are decided by the function-level scan, \
                     never by a silent Elementwise fallback)"
            )))
        },
        Ok,
    )
}

/// Re-derive the collection-op plan from a kernel function's typed facts.
///
/// Runs the same typed inputs the shared plan pass consumes — the **full**
/// statement scan's collection-op set (never the first matching statement),
/// the ABI dispatch contract, and (for matmul) the operand dims resolved
/// from the operands' tensor types — and returns the plan the function
/// carries, or `None` for a kernel whose op set is elementwise-only (no
/// recipe).
///
/// The emitters use this to cross-check a `DeviceProgram` kernel's **carried**
/// plan against the MIR function it was built from: a carried recipe that
/// disagrees with the function's typed op facts fails closed (A3) instead of
/// emitting a body that contradicts the declared plan.
///
/// # Errors
/// Returns [`PlanMappingError`] when the contract resolver cannot resolve the
/// operand shapes (rank, static dims, inner-dimension agreement), when a
/// recipe op has no resolved contract or no plan under it, when a body mixes
/// collection ops with conflicting recipes, or when the body carries a
/// collection op that is neither recipe-plannable nor a known elementwise
/// transform: **never a silent `Elementwise`.**
///
/// `TensorTranspose` is a contract recipe; the transformer recipes
/// (`TensorSumAxis` / `TensorSoftmax` / `TensorLayerNorm`) resolve through
/// [`CollectionKernelPlan::from_transformer_op`] (no `CollectionOpContract`
/// variant exists for them). A body whose complete op set MIXES distinct
/// recipes cannot carry one plan and fails here with a typed diagnostic —
/// the decomposition pass
/// ([`crate::kernel_decomposition::decompose_kernel_function`]) is the path
/// that splits such bodies into single-recipe subchain kernels.
pub fn kernel_plan_for_function(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
) -> Result<Option<CollectionKernelPlan>, PlanMappingError> {
    kernel_plan_for_function_with_limit(
        function,
        signature,
        validation,
        DEFAULT_STORAGE_BUFFER_LIMIT,
    )
}

/// Re-derive a kernel plan against an explicit per-target storage-buffer
/// capacity instead of the shared default. A kernel whose storage-buffer
/// binding count exceeds the selected [`StorageBufferLimitRecord`] capacity
/// cannot be emitted as one kernel, so the whole-function plan is refused
/// with a typed diagnostic and the callers fall through to the
/// decomposition path, which splits the body into budget-fitting kernels —
/// never a silent elementwise floor. The default wrapper keeps the
/// conservative shared minimum (the minimum across admitted lanes).
///
/// # Errors
/// Returns [`PlanMappingError`] when the signature exceeds the selected lane
/// limit or its typed recipe facts do not resolve.
pub fn kernel_plan_for_function_with_limit(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
) -> Result<Option<CollectionKernelPlan>, PlanMappingError> {
    kernel_plan_for_function_with_options(function, signature, validation, limit, false, true)
}

/// [`kernel_plan_for_function`] for a function whose program folds resident transposes
/// (`crate::device_program::DeviceProgram::function_folds_resident_transposes`): a resident
/// transpose (`radix_mir::resident_transpose`) leaves the recipe census and the product's plan
/// carries `MatMulPlan::right_transposed`. Without the fold the body mixes two recipes and is
/// refused, as [`kernel_plan_for_function`] refuses it.
///
/// # Errors
/// As [`kernel_plan_for_function_with_limit`].
pub fn kernel_plan_for_function_with_resident_transposes(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
    resident_transposes: bool,
    recognizes_permute_swap: bool,
) -> Result<Option<CollectionKernelPlan>, PlanMappingError> {
    kernel_plan_for_function_with_options(
        function,
        signature,
        validation,
        DEFAULT_STORAGE_BUFFER_LIMIT,
        resident_transposes,
        recognizes_permute_swap,
    )
}

fn kernel_plan_for_function_with_options(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
    limit: StorageBufferLimitRecord,
    resident_transposes: bool,
    recognizes_permute_swap: bool,
) -> Result<Option<CollectionKernelPlan>, PlanMappingError> {
    let heap = |ty: radix_mir::MirType| {
        let carrier = validation.types.peel_access_marker(ty.semantic_id()).1;
        matches!(
            validation.types.get(carrier),
            radix_types::Type::Heap { .. }
        )
    };
    if function.locals.iter().any(|local| heap(local.ty))
        || function.temps.iter().any(|temp| heap(temp.ty))
    {
        return Err(
            PlanMappingError::mapping("priority heaps have no KIR device representation")
                .with_arg("reason", "priority_heap_host_only"),
        );
    }
    if crate::elementwise_plan::function_uses_complex_element(function, validation)
        || signature.resources().any(|resource| {
            crate::elementwise_plan::is_complex_element(resource.element_ty, validation)
        })
    {
        return Err(PlanMappingError::mapping(
            "complex tensor elements are not supported in KIR device plans yet",
        )
        .with_arg("reason", crate::elementwise_plan::COMPLEX_ELEMENT_NOT_YET));
    }
    // A scalar load from an output can observe another lane's write. Do not
    // apply this restriction to sequential or explicit lane-form bodies.
    if MirKernelSignature::is_elementwise_output_form(function, validation)
        && let Some(op) = function
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .filter_map(radix_mir::collection_ops::statement_collection_op)
            .find(|op| super::is_pointwise_scalar_math(*op))
        && function.blocks.iter().flat_map(|b| &b.statements).any(|s| {
            radix_mir::read_analysis::statement_read_locals(s)
                .iter()
                .any(|local| {
                    function
                        .params
                        .iter()
                        .any(|p| p.local == *local && p.mode == radix_mir::MirParamMode::MutRef)
                })
        })
    {
        let name = if op == MirCollectionOp::SinCos {
            "sincos"
        } else {
            "sqrt"
        };
        return Err(PlanMappingError::mapping(format!(
            "scalar {name} tensor expression reads a mutable output parameter"
        )));
    }
    // Static expansion is a typed barrier: every `TensorExpand` statement
    // must resolve an exact compatible static tensor witness before any
    // recipe is considered. A body whose expansion has no witness has no
    // kernel plan at all — never a guessed shape.
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorExpand)
            && radix_mir::tensor_expansion::TensorExpansion::for_call(function, call, validation)
                .is_none()
        {
            return Err(PlanMappingError::mapping(
                "tensor expansion has no exact compatible static tensor witness",
            ));
        }
    }
    // A kernel whose storage-buffer binding count exceeds the selected
    // `StorageBufferLimitRecord` capacity cannot be emitted as ONE kernel
    // (the shared default is the minimum across admitted lanes). The
    // whole-function plan is refused with a typed diagnostic so the callers
    // (faber, both emitters) fall through to the decomposition path, which
    // splits the body into budget-fitting kernels — never a silent
    // Elementwise floor.
    let buffer_count = signature
        .resources()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        .count();
    if !limit.admits(buffer_count) {
        return Err(PlanMappingError::mapping(
            storage_buffer_limit_error(buffer_count, limit).message,
        ));
    }
    if let Some((local, field)) = radix_mir::device_copy_into::pointwise_class_copy(function) {
        let output = &signature.output;
        if output.source_local != Some(local)
            || output.source_field() != Some(field)
            || output.access != radix_mir::MirKernelResourceAccess::ReadWrite
            || !signature.extra_outputs.is_empty()
            || signature.resources().any(|resource| {
                resource.element_count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
            })
        {
            return Err(PlanMappingError::mapping(
                "pointwise class-field copy requires a single writable field and concrete tensor extents",
            ));
        }
        return Ok(Some(CollectionKernelPlan::Elementwise));
    }
    // The shared-GEMV cross-check runs under the target-entry policy: a
    // host-owned host-locus parameter can only appear in a signature that was
    // built with that opt-in (the no-opt-in constructors refuse the body
    // outright), and a device-handle body derives the identical signature
    // under either policy. The equality check below therefore reproduces
    // exactly the policy the incoming `signature` was built with, and a
    // signature from any other form fails it as before.
    if let Some(plan) = radix_mir::shared_gemv::shared_input_gemv_plan(function, validation, true) {
        let expected = radix_mir::shared_gemv::signature(function, validation, None, true);
        if expected.as_ref().is_some_and(|s| {
            s.workgroup == signature.workgroup
                && s.dispatch_size == signature.dispatch_size
                && s.resources_by_binding()
                    .map(|r| {
                        (
                            r.group,
                            r.role,
                            r.kind,
                            r.binding,
                            r.access,
                            r.element_ty,
                            r.element_count,
                            r.source_local,
                        )
                    })
                    .eq(signature.resources_by_binding().map(|r| {
                        (
                            r.group,
                            r.role,
                            r.kind,
                            r.binding,
                            r.access,
                            r.element_ty,
                            r.element_count,
                            r.source_local,
                        )
                    }))
        }) {
            return Ok(Some(CollectionKernelPlan::SharedInputGemv(plan)));
        }
        return Err(PlanMappingError::mapping(
            "shared-input GEMV signature disagrees with its typed body",
        ));
    }
    if let Some(plan) =
        scan_plan(function, signature, validation).map_err(PlanMappingError::mapping)?
    {
        return Ok(Some(plan));
    }
    // A lane-form kernel (it carries the compiler-internal `Lane` builtin) is
    // one launch grid of independent scalar bodies; its `abs`/`maximum`/`sqrt`
    // collection-op statements are scalar math, not tensor recipes, so the
    // recipe scan does not apply. The caller derives the `LaneGrid` plan.
    if function
        .params
        .iter()
        .any(|param| param.mode == radix_mir::MirParamMode::Lane)
    {
        return Ok(None);
    }
    // Declared-recipe scan: a `FilumSum` declaration is the author-stated
    // recipe. The collection-op statement scan never sees it (the
    // declaration is not a collection op), so it resolves ahead of the op
    // scan; the source length `K` comes from the kernel signature's source
    // buffer — never guessed from the body. A second declared or recognized
    // recipe in the same body fails closed (one kernel, one recipe).
    //
    // The declared recipe resolves BEFORE the single-lane classification:
    // `FilumReduce` is not a `MirCollectionOp`, so `is_single_lane_form`
    // cannot see it, and a sequential single-lane early return here would
    // swallow the recipe.
    let filum_declarations = filum_sum_declarations(function);
    if !filum_declarations.is_empty() {
        if filum_declarations.len() > 1 {
            return Err(PlanMappingError::mapping(
                "kernel body carries more than one filum summa declaration (one recipe per kernel)",
            ));
        }
        let (filum, source_local) = &filum_declarations[0];
        let length = signature
            .resources()
            .find(|resource| resource.source_local == Some(*source_local))
            .map(|resource| resource.element_count)
            .ok_or_else(|| {
                PlanMappingError::mapping(format!(
                    "filum summa source local {source_local:?} has no storage-buffer resource in the kernel signature"
                ))
            })?;
        let plan = CollectionKernelPlan::from_filum_summa(filum, length).ok_or_else(|| {
            PlanMappingError::mapping(format!(
                "filum summa declaration has no kernel plan under its typed facts \
                 (lane width {}, source length {length})",
                filum.lane_width
            ))
        })?;
        for op in radix_mir::collection_ops::collection_ops_for_function(function) {
            if is_contract_recipe_op(op) || is_transformer_recipe_op(op) {
                return Err(PlanMappingError::mapping(format!(
                    "filum summa kernel body mixes a second recipe ({op:?}) with the declared distributed sum"
                )));
            }
        }
        return Ok(Some(plan));
    }
    // A single-lane kernel (no lane loop, one `mut` tensor) is a sequential
    // body: its collection-op statements are scalar math too. The caller
    // selects the `SingleLane` plan.
    if MirKernelSignature::is_single_lane_form(function, validation)
        && !function.blocks.iter().flat_map(|b| &b.statements).any(|s| {
            matches!(
                super::recipe_statement(s),
                Some(super::RecipeStatement::Permute(_))
            )
        })
    {
        return Ok(None);
    }
    // Live-recipe-statement census: the op scan below is deduplicated by op
    // kind, so two LIVE statements of the SAME recipe op would adopt ONE
    // plan by plan-equality — silently folding a multi-recipe body into a
    // single kernel whose matmul shapes read only the first statement. Fail
    // closed instead: one kernel, one recipe statement. Distinct-op mixes
    // stay with the scan below, whose `adopt_recipe` owns the pinned
    // "conflicting recipes" diagnostic.
    let stability_max_dead = radix_mir::abi::stability_max_is_dead(function);
    // A folded resident transpose is the matmul's out-major right operand, not a recipe of
    // its own: its call and forward copy leave the census.
    let all_residents = radix_mir::resident_transpose::resident_transposes(function, validation);
    let residents = all_residents.into_iter().filter(|resident| {
        resident_transposes
            || (recognizes_permute_swap
                && function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                    resident.is_view_statement(statement) && matches!(&statement.kind,
                    MirStatementKind::RuntimeCall { call, .. } if matches!(&call.intrinsic, MirIntrinsic::TensorPermute(map) if map.as_slice() == [1, 0]))
            }))
    }).collect::<Vec<_>>();
    let live_recipes = live_recipe_statements(function, signature, stability_max_dead, &residents);
    let permutes: Vec<_> = live_recipes
        .iter()
        .filter_map(|recipe| match recipe {
            super::RecipeStatement::Permute(statement) => Some(*statement),
            _ => None,
        })
        .collect();
    if !permutes.is_empty() {
        if live_recipes.len() != permutes.len() {
            return Err(PlanMappingError::mapping(
                "kernel body mixes a permute with another live recipe",
            ));
        }
        let plan = CollectionKernelPlan::from_permute_chain(function, &permutes, validation)
            .ok_or_else(|| PlanMappingError::mapping("invalid static tensor permute"))?;
        if let CollectionKernelPlan::Permute(p) = &plan {
            let MirStatementKind::RuntimeCall { call, .. } = &permutes[0].kind else {
                return Err(PlanMappingError::mapping(
                    "permute statement has no runtime call",
                ));
            };
            let source_element = call
                .args
                .first()
                .and_then(|source| radix_mir::local_ty::operand_ty(function, source))
                .and_then(|ty| radix_mir::abi::tensor_element_type(ty, validation));
            if signature.input.source_local
                != crate::kernel_plan::permute_input_origin(function, permutes[0])
                || signature.input.source_local.is_none()
                || signature.output.source_local.is_some_and(|local| {
                    !crate::kernel_plan::permute_result_reaches_local(
                        function,
                        permutes[permutes.len() - 1],
                        local,
                    )
                })
                || signature.input.kind != MirKernelResourceKind::StorageBuffer
                || signature.output.kind != MirKernelResourceKind::StorageBuffer
                || signature.input.access != radix_mir::MirKernelResourceAccess::Read
                || signature.output.access != radix_mir::MirKernelResourceAccess::Write
                || (signature.input.group, signature.input.binding)
                    == (signature.output.group, signature.output.binding)
                || !signature.extra_inputs.is_empty()
                || !signature.extra_outputs.is_empty()
                || !signature.accumulation_buffers.is_empty()
                || signature.input.element_count != p.elements
                || signature.output.element_count != p.elements
                || Some(signature.input.element_ty) != source_element
                || signature.input.element_ty != signature.output.element_ty
                || signature.workgroup
                    != (radix_mir::MirWorkgroupSize {
                        x: p.workgroup,
                        y: 1,
                        z: 1,
                    })
                || signature.dispatch_size
                    != (radix_mir::MirKernelDispatchSize {
                        x: p.elements,
                        y: 1,
                        z: 1,
                    })
            {
                return Err(PlanMappingError::mapping(
                    "permute resources disagree with its shape",
                ));
            }
        }
        return Ok(Some(plan));
    }
    if let Some(super::RecipeStatement::Collection(first, _)) = live_recipes.first().copied()
        && live_recipes.len() > 1
        && live_recipes.iter().all(
            |recipe| matches!(recipe, super::RecipeStatement::Collection(op, _) if *op == first),
        )
    {
        return Err(PlanMappingError::mapping(format!(
            "kernel body carries {} live {:?} recipe statements \
             (one recipe statement per kernel)",
            live_recipes.len(),
            first
        )));
    }
    // Scan ALL statements: the kernel body's plan is decided by its complete
    // collection-op set, never by the first matching statement.
    let mut ops = radix_mir::collection_ops::collection_ops_for_function(function);
    if !residents.is_empty()
        && !live_recipes.iter().any(|recipe| {
            matches!(
                recipe,
                super::RecipeStatement::Collection(MirCollectionOp::TensorTranspose, _)
            )
        })
    {
        ops.retain(|op| *op != MirCollectionOp::TensorTranspose);
    }
    if ops.is_empty() {
        return Ok(None);
    }
    // The ABI dispatch contract (reduction / matmul), when the body carries a
    // recipe op; elementwise-only bodies resolve no contract. Matmul shapes
    // are resolved once from the body's matmul statement scan.
    let contract = collection_op_contract(function, validation)?;
    // Run-time extents (`MatMulDispatch::Runtime`) carry no literal shapes:
    // the plan is built from the signature alone and the dims are read at
    // launch.
    let matmul_shapes = if matches!(
        contract,
        Some(CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime
        })
    ) {
        None
    } else {
        kernel_matmul_shapes(function, validation)?
    };
    let recipe = resolve_recipe_for_ops(
        ops,
        signature,
        function,
        validation,
        contract,
        matmul_shapes,
        stability_max_dead,
    )?;
    // A proven resident permute swap contributes no collection op to the census; its
    // product reads the source out-major even without the consumer's opt-in. The
    // resident transpose keeps needing the opt-in, because without it the transpose
    // is a recipe of its own.
    let resident_permutes = !resident_transposes
        && recognizes_permute_swap
        && has_resident_permute_swap(function, validation);
    if residents.is_empty() && !resident_permutes {
        return Ok(recipe);
    }
    match recipe {
        Some(CollectionKernelPlan::TiledMatMul(mut plan))
            if plan.batch == 1 && plan.right_batch == 1 =>
        {
            plan.right_transposed = true;
            Ok(Some(CollectionKernelPlan::TiledMatMul(plan)))
        }
        other => Err(PlanMappingError::mapping(format!(
            "a resident transpose needs an unbatched matmul recipe, but the body resolves to {other:?}"
        ))),
    }
}

/// Fold the body's (deduplicated) collection-op set into the single recipe
/// the kernel carries. Each recipe op must resolve to a plan; two distinct
/// recipe ops must resolve to the SAME plan or the body is refused (one
/// kernel, one recipe). Elementwise transforms contribute nothing; any
/// other op is unplannable.
fn resolve_recipe_for_ops(
    ops: Vec<MirCollectionOp>,
    signature: &MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    contract: Option<CollectionOpContract>,
    matmul_shapes: Option<MatMulShapes>,
    stability_max_dead: bool,
) -> Result<Option<CollectionKernelPlan>, PlanMappingError> {
    let mut recipe: Option<CollectionKernelPlan> = None;
    for op in ops {
        // A DEAD stability-max reduction is not a recipe — the same dead
        // skip the contract resolver applies (the `_stability_max` idiom of
        // the causal-softmax entries; the emitters' dead skips are the
        // precedent).
        if stability_max_dead
            && matches!(op, MirCollectionOp::TensorMax | MirCollectionOp::TensorMin)
        {
            continue;
        }
        if is_transformer_recipe_op(op) {
            // The transformer recipes have no `CollectionOpContract`
            // variant; the plan pass resolves them from the function's typed
            // facts (axis/epsilon from the trailing const operands, dims
            // from the operand tensor types) and cross-checks the signature's
            // element counts. A second distinct recipe must agree exactly
            // (never guessed).
            let plan =
                CollectionKernelPlan::from_transformer_op(signature, function, validation, op)
                    .ok_or_else(|| {
                        PlanMappingError::mapping(format!(
                            "collection op {op:?} has no kernel plan under its typed facts \
                             (axis/epsilon from the const operands, shapes from the tensor types)"
                        ))
                    })?;
            adopt_recipe(&mut recipe, op, plan)?;
        } else if is_contract_recipe_op(op) {
            // Contract recipes resolve through the shared closed-set
            // predicate — the same boundary the decomposition slice uses; a
            // second distinct recipe must agree exactly (never guessed).
            let Some(contract) = &contract else {
                return Err(PlanMappingError::mapping(format!(
                    "collection op {op:?} has a recipe but no resolved dispatch contract"
                )));
            };
            let shapes = if op == MirCollectionOp::TensorMatMul {
                matmul_shapes
            } else {
                None
            };
            let plan = CollectionKernelPlan::from_contract(signature, contract, op, shapes)
                .ok_or_else(|| {
                    PlanMappingError::mapping(format!(
                        "collection op {op:?} has no kernel plan under the resolved {contract:?} contract"
                    ))
                })?;
            adopt_recipe(&mut recipe, op, plan)?;
        } else if is_elementwise_collection_op(op) || super::is_pointwise_scalar_math(op) {
            // Elementwise transforms contribute no recipe; the function-level
            // scan decides them elementwise.
        } else {
            return Err(super::unplanned_collection_op(op));
        }
    }
    Ok(recipe)
}

/// Whether `function` carries a resident view whose call is the rank-2 `TensorPermute`
/// swap: such a view has no recipe of its own, so its product must fold it whatever
/// consumer built the program. The cheap statement scan first avoids the resident
/// analysis for bodies that carry no permute at all.
fn has_resident_permute_swap(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> bool {
    let carries_permute = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorPermute(_),
                        ..
                    },
                    ..
                }
            )
        });
    if !carries_permute {
        return false;
    }
    radix_mir::resident_transpose::resident_transposes(function, validation)
        .iter()
        .any(|resident| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    resident.is_view_statement(statement)
                        && matches!(
                            &statement.kind,
                            MirStatementKind::RuntimeCall {
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TensorPermute(map),
                                    ..
                                },
                                ..
                            } if map.as_slice() == [1, 0]
                        )
                })
        })
}

/// The body's LIVE recipe statements in scan order — statement level,
/// never deduplicated by op kind the way the op scan is. A recipe statement
/// whose destination is never read is dead (the same dead filter
/// `collection_ops_with_read_context` applies), and a dead stability-max
/// `TensorMax`/`TensorMin` is not a recipe (the same skip the op scan
/// applies).
fn live_recipe_statements<'a>(
    function: &'a MirFunction,
    signature: &MirKernelSignature,
    stability_max_dead: bool,
    residents: &[radix_mir::resident_transpose::ResidentTranspose],
) -> Vec<super::RecipeStatement<'a>> {
    let mut recipes = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(recipe) = super::recipe_statement(statement) else {
                continue;
            };
            let MirStatementKind::RuntimeCall { destination, .. } = &recipe.statement().kind else {
                continue;
            };
            if matches!(recipe, super::RecipeStatement::Collection(MirCollectionOp::TensorMax | MirCollectionOp::TensorMin, _) if stability_max_dead)
                || residents
                    .iter()
                    .any(|resident| resident.is_view_statement(statement))
            {
                continue;
            }
            if matches!(recipe, super::RecipeStatement::Permute(_)) {
                let exported = destination
                    .as_ref()
                    .and_then(radix_mir::read_analysis::place_local_base)
                    .is_some_and(|local| {
                        signature
                            .output_resources()
                            .any(|resource| resource.source_local == Some(local))
                    });
                if !exported && !super::permute_statement_is_live(function, statement) {
                    continue;
                }
            } else if destination
                .as_ref()
                .is_some_and(|dest| !radix_mir::read_analysis::place_is_read(function, dest))
            {
                continue;
            }
            recipes.push(recipe);
        }
    }
    recipes
}

/// The kernel body's `FilumSum` declarations: each entry is the declaration
/// facts plus the source local its lone tensor argument reads. The caller
/// admits exactly one per kernel (one recipe per kernel).
fn filum_sum_declarations(
    function: &MirFunction,
) -> Vec<(radix_mir::MirFilumReduceOp, MirLocalId)> {
    let aliases = radix_mir::abi::ParameterAliases::new(function);
    let mut declarations = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(filum),
                        args,
                        ..
                    },
                ..
            } = &statement.kind
            else {
                continue;
            };
            if filum.form != radix_mir::MirFilumForm::Declared {
                continue;
            }
            let Some(MirOperand::Place(place)) = args.first() else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirPlaceBase::Local(source_local) = place.base else {
                continue;
            };
            // Composition binds a callee's tensor parameter by a whole copy of
            // the caller's: the declaration reads the parameter's buffer
            // through the copy.
            let source_local = aliases.resolve(source_local);
            declarations.push((filum.clone(), source_local));
        }
    }
    declarations
}

/// Record `plan` as the kernel's recipe, refusing a second distinct recipe:
/// one kernel carries one plan, so two DIFFERENT plans for one body means
/// the body must be decomposed — never first-wins.
fn adopt_recipe(
    recipe: &mut Option<CollectionKernelPlan>,
    op: MirCollectionOp,
    plan: CollectionKernelPlan,
) -> Result<(), PlanMappingError> {
    if let Some(existing) = recipe.as_ref()
        && existing != &plan
    {
        return Err(PlanMappingError::mapping(format!(
            "kernel body mixes collection ops with conflicting recipes \
                 ({op:?} resolves to {plan:?}, but the body already carries {existing:?})"
        )));
    }
    *recipe = Some(plan);
    Ok(())
}
