//! Resolve collection-kernel recipes from typed MIR and ABI launch facts.
//!
//! Inputs must describe the same function: the applied `CollectionOpContract`, kernel resource
//! signature, operand shapes, and `MirValidationContext` type/layout tables cannot be mixed
//! across independently lowered programs. These borrowed APIs do not require a `ValidatedMir`
//! token themselves: callers must establish runtime-call arity, operand types, and producer/use
//! sequencing first, with all referenced type/index IDs in bounds. Element counts and tensor
//! dimensions are logical values, not packed bytes; shared-memory layouts record byte widths
//! separately. Literal dimension products used by matmul must fit `u64`; not all arithmetic here
//! is checked. Statement helpers use the first matching call in stored block/statement order,
//! without filtering dead calls; whole-function classification and decomposition enforce the
//! single-recipe boundary outside this file, in `device_program_plans` and `kernel_decomposition`.
//!
//! Constructors return owned plans without changing the input MIR or signature. `None` means
//! that no recipe was established, not that elementwise execution is safe. The mapping caller
//! supplies diagnostics and decides whether decomposition is possible. A constructed plan still
//! needs [`CollectionKernelPlan::validate`], whose checks dispatch to `validate.rs`; that check
//! neither revalidates MIR nor proves runtime shapes or backend support. Plan fields live in
//! `plan.rs`, and packed-layout admission lives in `packed.rs`.
//!
//! This file performs no I/O, process execution, device work, or diagnostic emission. Its only
//! effects are allocations for owned recipe data and scratch collections used during scans.

use super::plan::{
    AxisReductionPlan, BarrierPhase, BarrierPoint, BatchedAttentionKind, BatchedAttentionPlan,
    CausalMaskedSoftmaxPlan, CollectionKernelPlan, ComputePrecision, DistributedSumPlan,
    F32_ELEMENT_BYTE_WIDTH, GatherPlan, GroupedMatMulPlan, LayerNormalizationPlan, MATMUL_SHARED_A_BUFFER_NAME,
    MATMUL_SHARED_B_BUFFER_NAME, MATMUL_TILE, MatMulPlan, MatMulShapes, MatMulSharedMemory,
    OobPaddingPolicy, PlanDim, PlanEpsilon, REDUCTION_SHARED_BUFFER_NAME, ReduceOp, ReductionPlan,
    RmsNormalizationPlan, RopePlan, RowOpClass, RowOpDims, RowShape, RowSoftmaxBatch,
    RowSoftmaxMask, RowSoftmaxPlan, SharedMemoryLayout, SsmConv1dPlan, SsmScanPlan, TRANSPOSE_WORKGROUP_X,
    TransposePlan,
};
use super::validate::{
    PlanValidationError, validate_axis_reduction_plan, validate_batched_attention_plan,
    validate_causal_masked_softmax_plan, validate_distributed_sum_plan, validate_gather_plan,
    validate_grouped_matmul_plan, validate_matmul_plan, validate_quantized_matmul_plan,
    validate_reduction_plan, validate_rms_normalization_plan, validate_rope_plan,
    validate_row_softmax_plan, validate_ssm_conv1d_plan, validate_ssm_scan_plan,
    validate_transpose_plan,
};
use crate::abi::{CollectionOpContract, MatMulDispatch, MirKernelSignature};
use crate::tensor_type::{Dim, tensor_dims};
use crate::{
    MirCollectionOp, MirConstant, MirFunction, MirKernelResourceAccess, MirKernelResourceRole,
    MirLayoutKind, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall, MirScalarLayout,
    MirStatement, MirStatementKind, MirTempId, MirTerminatorKind, MirValidationContext,
    MirValueKind, MirWorkgroupSize,
};

/// Check that output resources are write-only storage buffers with distinct binding numbers.
///
/// Only the primary output and extra tuple outputs participate; inputs and accumulation
/// buffers are excluded. Distinctness compares `binding` alone, not `(group, binding)`, and
/// resource roles and element types are not checked. Success establishes no allocation
/// identity, extent, or input/output aliasing fact beyond those binding numbers. The signature
/// always has a primary output, so a single-output signature is checked by the same rules.
#[must_use = "the result-tuple contract is either coherent or not; callers must act on it"]
pub fn multi_output_contract_valid(signature: &MirKernelSignature) -> bool {
    use crate::abi::{MirKernelResourceAccess, MirKernelResourceKind};
    let mut bindings = std::collections::BTreeSet::new();
    for output in signature.output_resources() {
        if output.kind != MirKernelResourceKind::StorageBuffer
            || output.access != MirKernelResourceAccess::Write
            || !bindings.insert(output.binding)
        {
            return false;
        }
    }
    true
}

/// Return each output's logical element count in tuple order, primary output first.
///
/// The vector is nonempty and is not sorted by binding number. Counts are copied as stored,
/// including zero or a runtime-shape marker; this helper neither validates the signature nor
/// resolves launch-bound extents. A marker is not an allocatable length: callers must resolve
/// runtime resource counts before using these values as bounds. A consumer using a union
/// dispatch must guard each output with its own resolved extent.
#[must_use]
pub fn multi_output_output_extents(signature: &MirKernelSignature) -> Vec<u64> {
    signature
        .output_resources()
        .map(|output| output.element_count)
        .collect()
}

/// Return the maximum stored output element count for a union dispatch.
///
/// The primary output always participates; zero is returned when all output counts are zero.
/// This is not a sum: one launch covers the largest output, and each smaller output needs an
/// independent write guard. Runtime-shape markers are not resolved by this helper and compete
/// in the numeric maximum just like literal counts; its result is a concrete dispatch extent
/// only after every participating output count is concrete.
#[must_use]
pub fn multi_output_dispatch_extent(signature: &MirKernelSignature) -> u64 {
    multi_output_output_extents(signature)
        .into_iter()
        .max()
        .unwrap_or(0)
}

impl CollectionKernelPlan {
    /// Construct a recipe from an already-applied ABI contract and its collection operation.
    ///
    /// `signature` must carry the workgroup, dispatch, and resource counts produced for `contract`.
    /// `op` distinguishes operations sharing launch geometry, such as sum, mean, max, and min.
    /// For literal dense matmul, `matmul_shapes` must carry the exact per-matrix `(M, K, N)`
    /// and scalar layouts from the operand types; batch counts are derived from resource counts.
    /// It is unused by the other arms, including runtime matmul. Matmul dimension and batch
    /// products must fit `u64` before calling; the batch checks use ordinary multiplication.
    ///
    /// Returns `None` for an operation/contract/shape mismatch or a `RowReduction` contract;
    /// row-reduction recipe facts resolve through [`Self::from_transformer_op`] instead. A runtime
    /// matmul starts with the tiled class and zero dormant literal dimensions. The checks are
    /// recipe-specific: success does not establish every resource fact or static plan invariant.
    /// Call [`Self::validate`] separately. This method never selects an elementwise fallback.
    ///
    /// The checks are intentionally narrower than complete signature validation. Reduction checks
    /// launch geometry and partial-output count, but does not compare the input count with
    /// `length`. Literal matmul derives batches from input/right/output counts; runtime matmul
    /// needs an extent resource and at least one runtime-shaped matrix resource, without checking
    /// dispatch. Grouped matmul requires exactly one extra input; dense matmul permits a fused
    /// elementwise tail's later inputs. Attention checks output dispatch and a 64-lane workgroup,
    /// then copies the contract's axes, layout, and scale. State-space recipes compare only the
    /// primary input/output extent and 1D launch, not their extra operand resources.
    ///
    /// # Panics
    /// Matmul dimension products that overflow can panic when overflow checks are enabled.
    #[must_use]
    pub fn from_contract(
        signature: &MirKernelSignature,
        contract: &CollectionOpContract,
        op: MirCollectionOp,
        matmul_shapes: Option<MatMulShapes>,
    ) -> Option<CollectionKernelPlan> {
        match *contract {
            // A row-reduction contract carries launch geometry, not the epsilon, axis,
            // or tensor facts needed for a recipe. Refuse this route rather than guess;
            // `from_transformer_op` resolves the row recipe from typed MIR.
            CollectionOpContract::RowReduction { .. } => None,
            CollectionOpContract::Reduction {
                length,
                workgroup_x,
                partials,
            } => {
                let reduce_op = match op {
                    MirCollectionOp::Sum => ReduceOp::Sum,
                    MirCollectionOp::TensorMean => ReduceOp::Mean,
                    MirCollectionOp::TensorMax => ReduceOp::Max,
                    MirCollectionOp::TensorMin => ReduceOp::Min,
                    _ => return None,
                };
                if !signature_matches_reduction(signature, length, workgroup_x, partials) {
                    return None;
                }
                Some(CollectionKernelPlan::TreeReduction(ReductionPlan {
                    op: reduce_op,
                    length,
                    workgroup_x,
                    partials,
                    shared_memory: reduction_shared_memory(workgroup_x),
                    barriers: reduction_barrier_schedule(workgroup_x),
                    oob_padding: OobPaddingPolicy::ZeroFill,
                }))
            }
            CollectionOpContract::MatMul {
                dispatch:
                    MatMulDispatch::Literal {
                        dispatch_x,
                        dispatch_y,
                    },
            } => {
                if op != MirCollectionOp::TensorMatMul {
                    return None;
                }
                let Some(shapes) = matmul_shapes else {
                    // The recipe needs the exact operand dims; the contract
                    // alone cannot reconstruct them from the tile grid.
                    return None;
                };
                let tile = MATMUL_TILE;
                // Batch facts derive from the signature's
                // own element counts — the ABI resource extents of the
                // operand tensors (`batch·M·K` left, `right_batch·K·N`
                // right, `batch·M·N` output). An exact division with a
                // positive quotient is a typed-fact derivation, never a
                // guess: anything else fails closed below.
                let (batch, right_batch) = matmul_batch_from_signature(signature, shapes)?;
                if !shapes_match_matmul_dispatch(shapes, dispatch_x, dispatch_y, tile, batch) {
                    return None;
                }
                if !signature_matches_matmul(signature, dispatch_x, dispatch_y, shapes) {
                    return None;
                }
                Some(CollectionKernelPlan::TiledMatMul(MatMulPlan {
                    dims: crate::kernel_plan::MatMulDims::Literal {
                        m: shapes.m,
                        k: shapes.k,
                        n: shapes.n,
                    },
                    m: shapes.m,
                    k: shapes.k,
                    n: shapes.n,
                    left_layout: shapes.left_layout,
                    right_layout: shapes.right_layout,
                    tile,
                    workgroup_x: signature.workgroup.x,
                    workgroup_y: signature.workgroup.y,
                    shared_memory: matmul_shared_memory(tile),
                    barriers: matmul_barrier_schedule(),
                    oob_padding: OobPaddingPolicy::ZeroFill,
                    batch,
                    right_batch,
                    right_transposed: false,
                }))
            }
            // Runtime dimensions are unavailable during recipe construction. Start with
            // the tiled class, whose guards can express all three tails; concrete launch
            // shapes can select a specialized class later. Zeroes are dormant literal
            // fields, not zero-sized matrix facts.
            CollectionOpContract::MatMul {
                dispatch: MatMulDispatch::Runtime,
            } => {
                if op != MirCollectionOp::TensorMatMul {
                    return None;
                }
                if !signature_matches_matmul_runtime(signature) {
                    return None;
                }
                let tile = MATMUL_TILE;
                Some(CollectionKernelPlan::TiledMatMul(MatMulPlan {
                    dims: crate::kernel_plan::MatMulDims::Runtime {
                        class: crate::kernel_plan::MatMulClass::Tiled,
                    },
                    m: 0,
                    k: 0,
                    n: 0,
                    left_layout: MirScalarLayout::F32,
                    right_layout: MirScalarLayout::F32,
                    tile,
                    workgroup_x: signature.workgroup.x,
                    workgroup_y: signature.workgroup.y,
                    shared_memory: matmul_shared_memory(tile),
                    barriers: matmul_barrier_schedule(),
                    oob_padding: OobPaddingPolicy::ZeroFill,
                    batch: 1,
                    right_batch: 1,
                    right_transposed: false,
                }))
            }
            CollectionOpContract::Transpose { m, n } => {
                if op != MirCollectionOp::TensorTranspose {
                    return None;
                }
                if !signature_matches_transpose(signature, m, n) {
                    return None;
                }
                Some(CollectionKernelPlan::Transpose(TransposePlan {
                    m,
                    n,
                    workgroup_x: signature.workgroup.x,
                    dispatch_x: signature.dispatch_size.x,
                    batched: None,
                }))
            }
            CollectionOpContract::BatchedTranspose { batch, m, n } => {
                if op != MirCollectionOp::TensorTranspose {
                    return None;
                }
                // The batched transpose must agree with the signature's
                // own element counts — the operand's full extent
                // (`batch·M·N`) with the trailing dims already pinned by the
                // contract. An exact division with a positive quotient
                // agreeing with the carried batch is a typed-fact
                // cross-check, never a guess; anything else fails closed.
                if !signature_matches_batched_transpose(signature, batch, m, n) {
                    return None;
                }
                Some(CollectionKernelPlan::Transpose(TransposePlan {
                    m,
                    n,
                    workgroup_x: signature.workgroup.x,
                    dispatch_x: signature.dispatch_size.x,
                    batched: Some(batch),
                }))
            }
            CollectionOpContract::QuantizedMatMul {
                dispatch_x,
                dispatch_y,
                m,
                k,
                n,
                layout,
            } => {
                if op != MirCollectionOp::TensorQuantizedMatMul {
                    return None;
                }
                let shapes = MatMulShapes {
                    m,
                    k,
                    n,
                    left_layout: MirScalarLayout::F32,
                    right_layout: MirScalarLayout::F32,
                };
                if !shapes_match_matmul_dispatch(shapes, dispatch_x, dispatch_y, MATMUL_TILE, 1) {
                    return None;
                }
                if !signature_matches_matmul(signature, dispatch_x, dispatch_y, shapes) {
                    return None;
                }
                // F32 falls back to TiledMatMul; packed layouts
                // keep QuantizedMatMul. The signature already matches the
                // shared tile grid.
                Some(super::admit_quantized_matmul(layout, shapes))
            }
            CollectionOpContract::GroupedMatMul {
                dispatch_x,
                dispatch_y,
                m,
                k,
                n,
                groups,
                layout,
            } => {
                if op != MirCollectionOp::TensorGroupedMatMul {
                    return None;
                }
                let shapes = MatMulShapes {
                    m,
                    k,
                    n,
                    left_layout: MirScalarLayout::F32,
                    right_layout: MirScalarLayout::F32,
                };
                if !shapes_match_matmul_dispatch(shapes, dispatch_x, dispatch_y, MATMUL_TILE, 1) {
                    return None;
                }
                if !signature_matches_grouped_matmul(
                    signature, dispatch_x, dispatch_y, shapes, groups,
                ) {
                    return None;
                }
                Some(CollectionKernelPlan::GroupedMatMul(GroupedMatMulPlan {
                    m,
                    k,
                    n,
                    groups,
                    layout,
                    tile: MATMUL_TILE,
                    workgroup_x: signature.workgroup.x,
                    workgroup_y: signature.workgroup.y,
                }))
            }
            CollectionOpContract::BatchedAttention {
                kind,
                kv_heads,
                q_per_kv,
                seq,
                head_dim,
                hidden,
                layout,
                rotate_half,
                scale_bits,
                output_elements,
            } => {
                if op != MirCollectionOp::TensorBatchedAttention
                    || signature.dispatch_size.x != output_elements
                    || signature.dispatch_size.y != 1
                    || signature.dispatch_size.z != 1
                    || signature.workgroup != (MirWorkgroupSize { x: 64, y: 1, z: 1 })
                {
                    return None;
                }
                Some(CollectionKernelPlan::BatchedAttention(
                    BatchedAttentionPlan {
                        kind,
                        kv_heads,
                        q_per_kv,
                        seq,
                        head_dim,
                        hidden,
                        layout,
                        rotate_half,
                        output_strides: attention_output_strides(
                            kind, q_per_kv, seq, head_dim, hidden,
                        ),
                        scale_bits,
                        decode_outputs_per_workgroup: attention_decode_outputs_per_workgroup(
                            kind, seq,
                        ),
                    },
                ))
            }
            CollectionOpContract::SsmConv1d {
                length,
                channels,
                kernel_width,
                layout,
            } => {
                if op != MirCollectionOp::TensorSsmConv1d {
                    return None;
                }
                if !signature_matches_ssm_extent(signature, length.saturating_mul(channels)) {
                    return None;
                }
                Some(CollectionKernelPlan::SsmConv1d(SsmConv1dPlan {
                    length,
                    channels,
                    kernel_width,
                    layout,
                }))
            }
            CollectionOpContract::SsmScan {
                length,
                state_dim,
                layout,
            } => {
                if op != MirCollectionOp::TensorSsmScan {
                    return None;
                }
                if !signature_matches_ssm_extent(signature, length.saturating_mul(state_dim)) {
                    return None;
                }
                Some(CollectionKernelPlan::SsmScan(SsmScanPlan {
                    length,
                    state_dim,
                    layout,
                }))
            }
        }
    }

    /// Construct a declared distributed-sum recipe with a shared-memory tree fallback.
    ///
    /// There is no `CollectionOpContract` variant for this declaration. The caller supplies the
    /// `MirFilumReduceOp` captured by lowering (including term-body MIR and coordinate binders)
    /// and resolves `length` from the declaration's source resource, not from its body. The
    /// constructor clones the declaration unchanged; referenced identities must remain coherent
    /// with the originating MIR. It does not check the declaration's form or captured body.
    ///
    /// The tree fields use the same shared-memory and barrier builders as
    /// [`CollectionKernelPlan::TreeReduction`], with `ceil(length / lane_width)` partials. This
    /// retains a portable algorithm for consumers without a native collective; it does not
    /// establish that any particular backend emits it.
    /// A lane width of one is valid and needs only the post-load barrier.
    ///
    /// Returns `None` for zero length or a lane width that is zero or not a power of two.
    /// The constructor does not enforce the shared-memory limit; call [`Self::validate`] before
    /// consumption. No signature is checked here.
    #[must_use]
    pub fn from_filum_summa(
        thread: &crate::MirFilumReduceOp,
        length: u64,
    ) -> Option<CollectionKernelPlan> {
        let workgroup_x = thread.lane_width;
        if workgroup_x == 0 || !workgroup_x.is_power_of_two() || length == 0 {
            return None;
        }
        let partials = length.div_ceil(u64::from(workgroup_x));
        Some(CollectionKernelPlan::DistributedSum(DistributedSumPlan {
            thread: thread.clone(),
            length,
            workgroup_x,
            partials,
            shared_memory: reduction_shared_memory(workgroup_x),
            barriers: reduction_barrier_schedule(workgroup_x),
            oob_padding: OobPaddingPolicy::ZeroFill,
        }))
    }

    /// Resolve an axis, row, rotary-embedding, or gather recipe from typed runtime calls.
    ///
    /// `function`, `signature`, and `validation` must come from the same lowered program; runtime
    /// call arity and operand typing must already be validated. Helpers inspect the first matching
    /// call, so the caller must classify the whole body or isolate a single-recipe subchain first.
    /// Shapes come from the function's local/temp types and the matching validation type arena,
    /// not from names or numerical binding positions.
    ///
    /// Literal recipes compare flattened input/output counts, not workgroup or dispatch geometry.
    /// Sum-axis admits ranks 1-2 and a literal in-range axis. Row softmax admits literal ranks 1-4
    /// (runtime ranks 1-4, unmasked); higher literal ranks fold leading axes into rows and may carry a
    /// restricted additive mask. Layer norm and RMS norm admit ranks 1-2 with a last-axis const;
    /// RMS norm also checks that its gamma local has a read-only input resource. `RoPE` admits
    /// literal ranks 1-2 and checks the explicit table operand. Causal softmax requires rank 2.
    /// Gather checks table/result/id ranks, paired extents, and each resource's own count or
    /// runtime marker. An optional gather layout is admitted but is not stored in `GatherPlan`.
    ///
    /// Runtime row recipes require runtime-shaped input/output resources and reject a temporary
    /// input. They retain a shape class instead of concrete row extents; launch-time checks are
    /// still needed. `RowMapped` additionally requires the call to write the signature's whole
    /// output local with no same-kernel consumer beyond plain forwarding and return; an unread
    /// result also qualifies. Other accepted bodies keep `Generic1D`. Epsilon bits are stored at
    /// f32 precision; zero marks a dynamic epsilon, though literal positive zero is also accepted
    /// for layer norm (negative zero retains its sign bit). Explicit axes and `RoPE` position/width
    /// must be direct integer constants; epsilon also accepts the uniquely materialized temporary
    /// recognized by [`literal_const_operand`].
    ///
    /// Returns `None` for unsupported operations, absent facts, or failed recipe-specific checks.
    /// That is a refusal, not an elementwise fallback. Success is not static validation; call
    /// [`Self::validate`] separately. This method emits no diagnostics.
    ///
    /// # Panics
    /// Malformed runtime calls with missing operands can panic at direct argument indexing;
    /// validated call arity is a precondition. Type or shape-index IDs outside the supplied
    /// validation arenas can also panic during tensor-shape lookup.
    #[must_use]
    pub fn from_transformer_op(
        signature: &MirKernelSignature,
        function: &MirFunction,
        validation: &MirValidationContext<'_>,
        op: MirCollectionOp,
    ) -> Option<CollectionKernelPlan> {
        match op {
            MirCollectionOp::TensorSumAxis => {
                let (dims, axis) = transformer_recipe_shape(function, validation, op)?;
                let input_count = dims_product(&dims)?;
                let output_count = dims_without_axis_product(&dims, axis)?;
                if !signature_matches_transformer_counts(signature, input_count, output_count) {
                    return None;
                }
                Some(CollectionKernelPlan::AxisReduction(AxisReductionPlan {
                    op: ReduceOp::Sum,
                    axis,
                    projection: axis_reduction_projection(&dims, axis)?,
                }))
            }
            MirCollectionOp::TensorSoftmax | MirCollectionOp::TensorLayerNorm => {
                if let Some((typed_dims, axis)) =
                    transformer_recipe_shape_typed(function, validation, op)
                        .filter(|(dims, _)| dims.iter().any(|dim| matches!(dim, Dim::Runtime)))
                {
                    // A run-time row softmax runs over the contiguous rows of its
                    // operand: the body reads the last axis as the width and the
                    // element count from every axis, so leading head/query axes
                    // (ranks 3-4) fold into the rows exactly as rank 2's one row
                    // axis does. A masked (`scores + mask`) operand is a temp, which
                    // `runtime_rowop_dims` refuses: the mask is not a run-time fact.
                    if op == MirCollectionOp::TensorSoftmax && typed_dims.len() > 4 {
                        return None;
                    }
                    let dims = runtime_rowop_dims(signature, function, op, &typed_dims)?;
                    return Some(if op == MirCollectionOp::TensorSoftmax {
                        CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
                            dims,
                            axis,
                            batched: None,
                        })
                    } else {
                        let epsilon =
                            layer_norm_const_facts(function, validation, &typed_dims, axis)?;
                        CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
                            dims,
                            axis,
                            epsilon,
                        })
                    });
                }
                let (dims, axis) = transformer_recipe_shape(function, validation, op)?;
                let axis_index = usize::try_from(axis).ok()?;
                let count = dims_product(&dims)?;
                if !signature_matches_transformer_counts(signature, count, count) {
                    return None;
                }
                if op == MirCollectionOp::TensorSoftmax && dims.len() > 2 {
                    // A rank-3/4 softmax is the batched row
                    // law — leading head/query axes fold into the row
                    // count, the last axis stays the row width, and the
                    // additive-idiom mask (when present) rides the plan as
                    // an operand fact.
                    return batched_row_softmax_plan(signature, function, validation, &dims, axis);
                }
                let plan = if op == MirCollectionOp::TensorSoftmax {
                    CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
                        dims: RowOpDims::Literal {
                            rows: count.checked_div(dims[axis_index])?,
                            width: dims[axis_index],
                        },
                        axis,
                        batched: None,
                    })
                } else {
                    let typed_dims: Vec<Dim> = dims.iter().copied().map(Dim::Literal).collect();
                    let epsilon =
                        layer_norm_const_facts(function, validation, &typed_dims, axis)?;
                    CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
                        dims: RowOpDims::Literal {
                            rows: count.checked_div(dims[axis_index])?,
                            width: dims[axis_index],
                        },
                        axis,
                        epsilon,
                    })
                };
                Some(plan)
            }
            MirCollectionOp::TensorRmsNorm => rms_norm_plan(signature, function, validation, op),
            MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf => {
                rope_plan(signature, function, validation, op)
            }
            MirCollectionOp::TensorGather => {
                // The row-gather recipe resolves the rank-2 `[V, D]`
                // table dims and the id-vector length `T` (from the output
                // row count) and cross-checks the signature's input/output
                // element counts plus the ids extra-input count.
                let (table_rows, table_cols, id_count) = gather_recipe_facts(function, validation)?;
                // Validate an optional layout independently of gather shape facts.
                // GatherPlan has no layout field, so admission does not preserve a
                // packed-layout discriminator in the carried recipe.
                if let Some(operand) =
                    super::trailing_layout_operand(function, MirCollectionOp::TensorGather)
                {
                    super::packed_layout_from_operand(operand).ok()?;
                }
                let literal = table_rows
                    .literal()
                    .zip(table_cols.literal())
                    .zip(id_count.literal());
                match literal {
                    Some(((table_rows, table_cols), id_count)) => {
                        let input_count = table_rows.saturating_mul(table_cols);
                        let output_count = id_count.saturating_mul(table_cols);
                        if !signature_matches_transformer_counts(
                            signature,
                            input_count,
                            output_count,
                        ) {
                            return None;
                        }
                        if signature.extra_inputs.len() != 1
                            || signature.extra_inputs[0].element_count != id_count
                        {
                            return None;
                        }
                    }
                    // A run-time extent is a launch fact, so a
                    // resource sized from it carries the runtime-shaped
                    // marker instead of a count. Each resource is checked
                    // against the extents IT is sized from — the table
                    // input from `[V, D]`, the output from `[T, D]`, the
                    // ids extra input from `[T]` — because the signature
                    // builder marks each resource independently. Requiring
                    // every resource to be runtime-shaped would refuse a
                    // run-time table with literal ids (and the converse).
                    // The ranks and the paired extents were already checked
                    // by [`gather_recipe_facts`].
                    None => {
                        if signature.extra_inputs.len() != 1
                            || !gather_count_matches_extents(
                                &signature.input,
                                &[table_rows, table_cols],
                            )
                            || !gather_count_matches_extents(
                                &signature.output,
                                &[id_count, table_cols],
                            )
                            || !gather_count_matches_extents(
                                &signature.extra_inputs[0],
                                &[id_count],
                            )
                        {
                            return None;
                        }
                    }
                }
                Some(CollectionKernelPlan::Gather(GatherPlan {
                    table_rows,
                    table_cols,
                    id_count,
                }))
            }
            MirCollectionOp::TensorCausalMaskedSoftmax => {
                if let Some((typed_dims, _axis)) =
                    transformer_recipe_shape_typed(function, validation, op)
                        .filter(|(dims, _)| dims.iter().any(|dim| matches!(dim, Dim::Runtime)))
                {
                    // Ranks 3-4 fold leading head axes into rows; the causal
                    // matrix is the trailing two axes (row = query, col = key).
                    if !(2..=4).contains(&typed_dims.len()) {
                        return None;
                    }
                    let dims = runtime_rowop_dims(signature, function, op, &typed_dims)?;
                    let rows = literal_dim_or_zero(typed_dims[typed_dims.len() - 2]);
                    let cols = literal_dim_or_zero(typed_dims[typed_dims.len() - 1]);
                    return Some(CollectionKernelPlan::CausalMaskedSoftmax(
                        CausalMaskedSoftmaxPlan { dims, rows, cols },
                    ));
                }
                // The causal masked-row softmax recipe resolves the
                // rank-2 causal score matrix dims (row = query extent, col =
                // key extent) and keeps the same shape end to end.
                let (dims, _axis) = transformer_recipe_shape(function, validation, op)?;
                if dims.len() != 2 {
                    return None;
                }
                let count = dims_product(&dims)?;
                if !signature_matches_transformer_counts(signature, count, count) {
                    return None;
                }
                Some(CollectionKernelPlan::CausalMaskedSoftmax(
                    CausalMaskedSoftmaxPlan {
                        dims: RowOpDims::Literal {
                            rows: dims[0],
                            width: dims[1],
                        },
                        rows: dims[0],
                        cols: dims[1],
                    },
                ))
            }
            _ => None,
        }
    }

    /// Check the static invariants retained in this recipe without mutating it.
    ///
    /// `validate.rs` owns per-recipe checks: reduction/matmul barrier and memory facts, literal
    /// extent floors, batch laws, and selected recipe constraints. Grid reduction checks a
    /// power-of-two workgroup, nonzero partial capacity, a nonempty optional group shape, and
    /// checked group/slot products. `group_shape: None` counts as one scalar group; `Some([])`
    /// is rejected, but zero extents inside a nonempty shape are not independently rejected.
    /// Scan also checks nonzero groups and element width, and that summary slots fit `u32`
    /// and their byte count fits `u64`. Neither check binds the source-resource index or rank.
    ///
    /// This is not MIR, signature, or emitted-control-flow validation. Axis, operand, epsilon,
    /// and resource compatibility facts established during construction are not reconstructed.
    /// Public payloads can be edited independently: success does not cross-check duplicated
    /// dimensions, bind resource indices, or prove that a plan still describes its source MIR.
    /// Barrier checks inspect phase order/counts, not CFG dominance or uniform execution, and
    /// shared-memory sizing bounds each buffer separately rather than their combined allocation.
    /// `Elementwise`, `LayerNormalization`, `LaneGrid`, and `SingleLane` return success without
    /// additional checks. Unbatched row softmax also has no static checks. Runtime RMS norm and
    /// causal softmax skip literal extent checks; launch-bound shapes remain the launch caller's
    /// responsibility.
    ///
    /// # Errors
    /// Returns the first [`PlanValidationError`] produced by the selected recipe's checks.
    /// Success does not imply that a backend implements or can launch the recipe.
    pub fn validate(&self) -> Result<(), PlanValidationError> {
        match self {
            CollectionKernelPlan::SharedInputGemv(plan) => {
                if plan.is_valid() {
                    Ok(())
                } else {
                    Err(PlanValidationError::SharedInputGemvInvalid)
                }
            }
            CollectionKernelPlan::TreeReduction(plan) => validate_reduction_plan(plan),
            CollectionKernelPlan::TiledMatMul(plan) => validate_matmul_plan(plan),
            CollectionKernelPlan::Transpose(plan) => validate_transpose_plan(plan),
            CollectionKernelPlan::AxisReduction(plan) => validate_axis_reduction_plan(plan),
            // Row geometry and operand facts were checked during construction; only
            // the optional batch/mask count law is retained for static checking here.
            CollectionKernelPlan::RowSoftmax(plan) => validate_row_softmax_plan(plan),
            // These plans retain extent floors, not all source operands. Validation
            // cannot repeat the axis, epsilon, affine, or table-compatibility checks.
            CollectionKernelPlan::Gather(plan) => validate_gather_plan(plan),
            CollectionKernelPlan::RmsNormalization(plan)
                if matches!(plan.dims, RowOpDims::Runtime { .. }) =>
            {
                // Runtime row extents have no static positive-width fact;
                // the call-site launch re-checks the bound axes and floor.
                Ok(())
            }
            CollectionKernelPlan::RmsNormalization(plan) => validate_rms_normalization_plan(plan),
            CollectionKernelPlan::Rope(plan) => validate_rope_plan(plan),
            CollectionKernelPlan::CausalMaskedSoftmax(plan)
                if matches!(plan.dims, RowOpDims::Runtime { .. }) =>
            {
                // Runtime row/column extents are launch facts, not static
                // plan dimensions; the literal plan keeps its positive floor.
                Ok(())
            }
            CollectionKernelPlan::CausalMaskedSoftmax(plan) => {
                validate_causal_masked_softmax_plan(plan)
            }
            CollectionKernelPlan::QuantizedMatMul(plan) => validate_quantized_matmul_plan(plan),
            CollectionKernelPlan::GroupedMatMul(plan) => validate_grouped_matmul_plan(plan),
            CollectionKernelPlan::BatchedAttention(plan) => validate_batched_attention_plan(plan),
            CollectionKernelPlan::SsmConv1d(plan) => validate_ssm_conv1d_plan(plan),
            CollectionKernelPlan::SsmScan(plan) => validate_ssm_scan_plan(plan),
            CollectionKernelPlan::DistributedSum(plan) => validate_distributed_sum_plan(plan),
            CollectionKernelPlan::LaneGrid {
                nested_workgroup: Some(workgroup),
                ..
            } if *workgroup == 0 || !workgroup.is_power_of_two() => {
                Err(PlanValidationError::NonPowerOfTwoWorkgroup {
                    workgroup_x: *workgroup,
                })
            }
            // A lane grid carries no static grid structure; the
            // lane domain is a call-site fact checked by `geometry_for_call`.
            CollectionKernelPlan::Elementwise
            | CollectionKernelPlan::LayerNormalization(_)
            | CollectionKernelPlan::LaneGrid { .. }
            | CollectionKernelPlan::SingleLane => Ok(()),
            CollectionKernelPlan::GridReduce {
                workgroup,
                partials_cap,
                group_shape,
                ..
            } => {
                if *workgroup == 0 || !workgroup.is_power_of_two() {
                    return Err(PlanValidationError::NonPowerOfTwoWorkgroup {
                        workgroup_x: *workgroup,
                    });
                }
                if *partials_cap == 0 {
                    return Err(PlanValidationError::GridReduceZeroPartialsCap);
                }
                if group_shape.as_ref().is_some_and(Vec::is_empty) {
                    return Err(PlanValidationError::GridReduceEmptyGroupShape);
                }
                let group_count = group_shape
                    .as_ref()
                    .map_or(Some(1), |shape| {
                        shape
                            .iter()
                            .try_fold(1_u64, |n, extent| n.checked_mul(*extent))
                    })
                    .ok_or(PlanValidationError::GridReduceGroupCountOverflow)?;
                u64::from(*partials_cap)
                    .checked_mul(group_count)
                    .ok_or(PlanValidationError::GridReducePartialSlotsOverflow)?;
                Ok(())
            }
            CollectionKernelPlan::Scan {
                workgroup,
                blocks_cap,
                group_count,
                partial_layout,
                element_bytes,
                ..
            } => {
                if *workgroup == 0 || !workgroup.is_power_of_two() {
                    return Err(PlanValidationError::NonPowerOfTwoWorkgroup {
                        workgroup_x: *workgroup,
                    });
                }
                if *blocks_cap == 0 {
                    return Err(PlanValidationError::ScanZeroBlocksCap);
                }
                if *group_count == 0 {
                    return Err(PlanValidationError::ScanZeroGroupCount);
                }
                if *element_bytes == 0 {
                    return Err(PlanValidationError::ScanZeroElementBytes);
                }
                let slots = u64::from(*blocks_cap)
                    .checked_mul(u64::from(*group_count))
                    .ok_or(PlanValidationError::ScanPartialSlotsOverflow)?;
                u32::try_from(slots).map_err(|_| PlanValidationError::ScanPartialSlotsOverflow)?;
                slots
                    .checked_mul(u64::from(partial_layout.element_bytes()))
                    .ok_or(PlanValidationError::ScanPartialSlotsOverflow)?;
                Ok(())
            }
        }
    }
}

/// Build row-major element strides for the selected attention output shape.
///
/// Projection Q uses `[kv_heads, q_per_kv, seq, head_dim]`; K/V use
/// `[kv_heads, seq, head_dim]` with an unused final stride of one. Scores and softmax use
/// `[kv_heads, q_per_kv, seq, seq]`. Sequence-major context uses `[seq, hidden]`, padded with
/// two ones. These are logical element strides, not byte offsets. Products saturate on
/// overflow; this helper alone does not prove that an output allocation is representable.
fn attention_output_strides(
    kind: BatchedAttentionKind,
    q_per_kv: u64,
    seq: u64,
    head_dim: u64,
    hidden: u64,
) -> [u64; 4] {
    match kind {
        BatchedAttentionKind::ProjectionQ => [
            q_per_kv.saturating_mul(seq).saturating_mul(head_dim),
            seq.saturating_mul(head_dim),
            head_dim,
            1,
        ],
        BatchedAttentionKind::ProjectionK | BatchedAttentionKind::ProjectionV => {
            [seq.saturating_mul(head_dim), head_dim, 1, 1]
        }
        BatchedAttentionKind::Scores | BatchedAttentionKind::Softmax => [
            q_per_kv.saturating_mul(seq).saturating_mul(seq),
            seq.saturating_mul(seq),
            seq,
            1,
        ],
        BatchedAttentionKind::ContextSequenceMajor => [hidden, 1, 1, 1],
    }
}

/// The M=1 projection body computes this many outputs per
/// 64-thread workgroup, so the same typed fact must drive the launch grid.
/// `seq` is the contract's step-row count (decode = 1); the score, softmax
/// and context kinds keep the generic one-thread-per-output law (`None`).
fn attention_decode_outputs_per_workgroup(kind: BatchedAttentionKind, seq: u64) -> Option<u64> {
    if seq == 1
        && matches!(
            kind,
            BatchedAttentionKind::ProjectionQ
                | BatchedAttentionKind::ProjectionK
                | BatchedAttentionKind::ProjectionV
        )
    {
        Some(crate::abi::PROJECTION_GEMV_DISPATCH_LANES)
    } else {
        None
    }
}

/// Resolve literal rotary-embedding facts and require shape-preserving input/output counts.
///
/// The fourth call operand, not an arbitrary parameter, must name the interleaved table.
/// The operation selects consecutive-pair versus split-half rotation; missing facts or
/// count disagreement return `None`.
fn rope_plan(
    signature: &MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<CollectionKernelPlan> {
    // The RoPE recipe resolves pos/dim from the trailing
    // const operands and the row width from the operand dims.
    // The caller-provided interleaved `[rows, dim/2, 3]` table
    // is the explicit fourth MIR operand; no unrelated kernel
    // parameter is eligible as a table. `TensorRopeHalf` selects
    // Qwen/NeoX rotate_half pairing; `TensorRope` stays llama
    // consecutive-pair.
    let (dims, axis) = transformer_recipe_shape(function, validation, op)?;
    let count = dims_product(&dims)?;
    if !signature_matches_transformer_counts(signature, count, count) {
        return None;
    }
    let (pos, dim, width, per_row, rows) = rope_plan_facts(function, validation, op, &dims, axis)?;
    Some(CollectionKernelPlan::Rope(RopePlan {
        pos,
        dim,
        width,
        per_row,
        rows,
        rotate_half: matches!(op, MirCollectionOp::TensorRopeHalf),
    }))
}

/// Resolve runtime RMS norm's epsilon, normalization extent, gamma local, and gamma extent.
///
/// Epsilon must be a literal that stays positive and finite when rounded to the program's
/// precision, or name a scalar local (dynamic).
/// Gamma must be rank 1 and extent-compatible with the normalization axis; a runtime gamma
/// against a literal width is refused. Resource presence/access is checked by `rms_norm_plan`.
/// Returns `None` when any operand, shape, or scalar-layout fact is unavailable.
fn rms_norm_runtime_const_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    dims: &[Dim],
    axis: u64,
) -> Option<(PlanEpsilon, Dim, MirLocalId, Dim)> {
    let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
    let call = super::RowCall::of(MirCollectionOp::TensorRmsNorm, args)?;
    let (epsilon, gamma) = (call.epsilon?, call.gamma?);
    let epsilon = row_epsilon(function, validation, call.input, epsilon, false)?;
    let norm_dim = *dims.get(usize::try_from(axis).ok()?)?;
    let gamma_ty = crate::local_ty::operand_local_ty(function, gamma)?;
    let gamma_dims = crate::tensor_type::tensor_dims(gamma_ty, validation).ok()?;
    if gamma_dims.len() != 1 || !affine_extent_agrees(gamma_dims[0], norm_dim) {
        return None;
    }
    let gamma_local = crate::read_analysis::operand_local(gamma)?;
    Some((epsilon, norm_dim, gamma_local, gamma_dims[0]))
}

/// Construct literal or runtime RMS norm only when gamma has a matching read-only input resource.
///
/// Literal input/output counts must agree with operand dimensions; runtime rows require the
/// runtime resource markers. Gamma is retained in the signature, not duplicated as a plan
/// field. Any missing fact or resource disagreement returns `None`.
fn rms_norm_plan(
    signature: &MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<CollectionKernelPlan> {
    if let Some((dims, axis)) = transformer_recipe_shape_typed(function, validation, op)
        .filter(|(dims, _)| dims.iter().any(|dim| matches!(dim, Dim::Runtime)))
    {
        let row_dims = runtime_rowop_dims(signature, function, op, &dims)?;
        let (epsilon, width_dim, gamma_local, gamma_dim) =
            rms_norm_runtime_const_facts(function, validation, &dims, axis)?;
        let gamma_resource = signature.extra_inputs.iter().find(|resource| {
            resource.source_local == Some(gamma_local)
                && match gamma_dim {
                    Dim::Literal(width) => resource.element_count == width,
                    Dim::Runtime => resource.is_runtime_shaped(),
                }
        })?;
        if gamma_resource.role != MirKernelResourceRole::Input
            || gamma_resource.access != MirKernelResourceAccess::Read
        {
            return None;
        }
        return Some(CollectionKernelPlan::RmsNormalization(
            RmsNormalizationPlan {
                dims: row_dims,
                axis,
                epsilon,
                width: literal_dim_or_zero(width_dim),
            },
        ));
    }
    // Literal RMS norm resolves the last-axis width from operand types and
    // epsilon from its literal or scalar-local source; gamma must match that width.
    let (dims, axis) = transformer_recipe_shape(function, validation, op)?;
    let count = dims_product(&dims)?;
    if !signature_matches_transformer_counts(signature, count, count) {
        return None;
    }
    let (epsilon, width, gamma_local) =
        rms_norm_const_facts(function, validation, &dims, axis)?;
    // Gamma is data, but it must still be present in the typed
    // kernel resource signature. This keeps plan admission tied
    // to the source ABI without adding gamma to the wire plan.
    let gamma_resource = signature.extra_inputs.iter().find(|resource| {
        resource.source_local == Some(gamma_local) && resource.element_count == width
    })?;
    if gamma_resource.role != MirKernelResourceRole::Input
        || gamma_resource.access != MirKernelResourceAccess::Read
    {
        return None;
    }
    Some(CollectionKernelPlan::RmsNormalization(
        RmsNormalizationPlan {
            dims: RowOpDims::Literal {
                rows: count.checked_div(width)?,
                width,
            },
            axis,
            epsilon,
            width,
        },
    ))
}

/// Barrier schedule for the tree-reduction recipe: one post-load barrier
/// (publishes each lane's partial to its own shared slot), then one barrier
/// after every tree halving step (`log2(workgroup_x)` steps for the
/// power-of-two workgroup).
///
/// The caller must provide a nonzero power of two. This helper does not
/// validate it: the step count is taken directly from `trailing_zeros`.
pub(super) fn reduction_barrier_schedule(workgroup_x: u32) -> Vec<BarrierPoint> {
    let mut barriers = vec![BarrierPoint {
        after: BarrierPhase::SharedMemoryLoad,
    }];
    barriers.extend((0..workgroup_x.trailing_zeros()).map(|_| BarrierPoint {
        after: BarrierPhase::ReductionStep,
    }));
    barriers
}

/// Shared-memory layout of the tree-floor reduction: one f32 slot per
/// workgroup lane, the slots the tree halving steps combine in place.
fn reduction_shared_memory(workgroup_x: u32) -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: F32_ELEMENT_BYTE_WIDTH,
        slot_count: workgroup_x,
        buffer_name: REDUCTION_SHARED_BUFFER_NAME.to_owned(),
    }
}

/// Per-K-tile barrier schedule for the tiled-matmul recipe: the
/// post-cooperative-load barrier (publishes the loaded A/B tiles to the
/// inner product), then the post-inner-product-step barrier (publishes the
/// read completion before the next K tile's cooperative load overwrites the
/// buffers). The K-tile loop repeats this pair `ceil(k / tile)` times.
pub(crate) fn matmul_barrier_schedule() -> Vec<BarrierPoint> {
    vec![
        BarrierPoint {
            after: BarrierPhase::SharedMemoryLoad,
        },
        BarrierPoint {
            after: BarrierPhase::InnerProductStep,
        },
    ]
}

/// The matmul recipe's two shared-memory operand tiles: `tile` × `tile` f32
/// slots each, the cooperative-load targets the per-K-tile barrier pair
/// guards. Callers use the canonical tile; its square must fit `u32`.
fn matmul_shared_memory(tile: u32) -> MatMulSharedMemory {
    MatMulSharedMemory {
        shared_a: SharedMemoryLayout {
            element_byte_width: F32_ELEMENT_BYTE_WIDTH,
            slot_count: tile * tile,
            buffer_name: MATMUL_SHARED_A_BUFFER_NAME.to_owned(),
        },
        shared_b: SharedMemoryLayout {
            element_byte_width: F32_ELEMENT_BYTE_WIDTH,
            slot_count: tile * tile,
            buffer_name: MATMUL_SHARED_B_BUFFER_NAME.to_owned(),
        },
    }
}

/// The matmul shapes must reproduce the contract's tile grid: `dispatch_y`
/// tiles the `M` rows and `dispatch_x` tiles the `N` columns. A
/// shapes/dispatch mismatch means the caller resolved shapes that disagree
/// with the contract the signature carries. A batched plan
/// folds the batch into `dispatch_y` — one padded row-block of
/// `ceil(M/tile)` tiles per batch — so an ordinary rank-2 launch
/// (`batch == 1`) uses the unbatched grid. `tile` must be nonzero and the
/// batch-folded grid height must fit `u64`.
fn shapes_match_matmul_dispatch(
    shapes: MatMulShapes,
    dispatch_x: u64,
    dispatch_y: u64,
    tile: u32,
    batch: u64,
) -> bool {
    let tile = u64::from(tile);
    if batch == 1 {
        if shapes.m == 1 {
            dispatch_y == 1 && dispatch_x == shapes.n.div_ceil(tile)
        } else {
            dispatch_y == shapes.m.div_ceil(tile) && dispatch_x == shapes.n.div_ceil(tile)
        }
    } else {
        dispatch_y == batch * shapes.m.div_ceil(tile) && dispatch_x == shapes.n.div_ceil(tile)
    }
}

/// Derive batch counts from the signature's resource extents; products must fit `u64`.
///
/// The left buffer holds `batch·M·K` elements and the right `right_batch·K·N`.
/// Both quotients must be positive and divide exactly, `right_batch` must
/// divide `batch`, and the output must hold exactly `batch·M·N`. Zero matrix
/// extents or contradictory counts return `None`; the right operand must be
/// the first extra input, and later extra inputs do not affect this check.
fn matmul_batch_from_signature(
    signature: &MirKernelSignature,
    shapes: MatMulShapes,
) -> Option<(u64, u64)> {
    if shapes.m == 0 || shapes.k == 0 || shapes.n == 0 {
        return None;
    }
    let left_count = signature.input.element_count;
    let right_count = signature
        .extra_inputs
        .first()
        .map_or(0, |resource| resource.element_count);
    if left_count == 0 || right_count == 0 {
        return None;
    }
    let batch = left_count / (shapes.m * shapes.k);
    let right_batch = right_count / (shapes.k * shapes.n);
    if batch == 0
        || right_batch == 0
        || batch * shapes.m * shapes.k != left_count
        || right_batch * shapes.k * shapes.n != right_count
        || !batch.is_multiple_of(right_batch)
        || signature.output.element_count != batch * shapes.m * shapes.n
    {
        return None;
    }
    Some((batch, right_batch))
}

/// The reduction signature must already carry the contract it was built
/// from: `apply_collection_op_contract` sets workgroup `(ws, 1, 1)`,
/// dispatch `(length, 1, 1)`, and output count `partials`.
fn signature_matches_reduction(
    signature: &MirKernelSignature,
    length: u64,
    workgroup_x: u32,
    partials: u64,
) -> bool {
    signature.workgroup.x == workgroup_x
        && signature.workgroup.y == 1
        && signature.workgroup.z == 1
        && signature.dispatch_size.x == length
        && signature.dispatch_size.y == 1
        && signature.dispatch_size.z == 1
        && signature.output.element_count == partials
}

/// The tiled-matmul recipes' launch workgroup: the `MATMUL_TILE` ×
/// `MATMUL_TILE` cooperative tile grid, one thread per tile slot.
///
/// WHY: three signature matchers (`signature_matches_matmul`,
/// `signature_matches_matmul_runtime`, `signature_matches_grouped_matmul`)
/// pin the same workgroup; one predicate keeps them from drifting apart.
fn matmul_workgroup_matches(signature: &MirKernelSignature) -> bool {
    signature.workgroup.x == MATMUL_TILE
        && signature.workgroup.y == MATMUL_TILE
        && signature.workgroup.z == 1
}

/// The matmul signature must already carry the contract it was built from:
/// `apply_collection_op_contract` sets workgroup `(8, 8, 1)`, the tile-grid
/// dispatch, and the operand buffers hold the flat `batch·M·K` (left) /
/// `right_batch·K·N` (right) element counts with the `batch·M·N` output —
/// `batch == 1` is the ordinary rank-2 law. The count law is the batch
/// derivation itself (`matmul_batch_from_signature`): a signature whose
/// extents contradict the shapes yields no batch facts and no plan, and a
/// signature with no right operand has no first extra input to count.
///
/// Extra inputs after the right operand are the operands of the elementwise
/// tail fused behind the matmul (`x.matmul(w) + b` carries `b`). They are
/// data-flow buffers, not part of the recipe: a body with one recipe and a
/// fused tail stays one whole-function kernel, so a kernel that stores into an
/// explicit output parameter keeps that parameter as its output instead of
/// decomposing into a matmul subchain that cannot name it.
fn signature_matches_matmul(
    signature: &MirKernelSignature,
    dispatch_x: u64,
    dispatch_y: u64,
    shapes: MatMulShapes,
) -> bool {
    if matmul_batch_from_signature(signature, shapes).is_none() {
        return false;
    }
    matmul_workgroup_matches(signature)
        && signature.dispatch_size.x == dispatch_x
        && signature.dispatch_size.y == dispatch_y
        && signature.dispatch_size.z == 1
}

/// The run-time-extent matmul signature must carry an 8x8x1 workgroup,
/// at least one runtime-shaped input/output/first-extra-input resource, and
/// at least one `TensorAxisExtent` resource (the extents the emitter reads).
/// Dispatch is a launch fact, so it is not checked. This predicate does not
/// prove that the first extra input is a right-operand storage buffer.
fn signature_matches_matmul_runtime(signature: &MirKernelSignature) -> bool {
    use crate::abi::MirKernelResourceKind;
    let has_extent = signature.extra_inputs.iter().any(|resource| {
        matches!(
            resource.kind,
            MirKernelResourceKind::TensorAxisExtent { .. }
        )
    });
    let runtime_shaped = signature.input.is_runtime_shaped()
        || signature.output.is_runtime_shaped()
        || signature
            .extra_inputs
            .first()
            .is_some_and(crate::abi::MirKernelResource::is_runtime_shaped);
    matmul_workgroup_matches(signature) && has_extent && runtime_shaped
}

/// The grouped-matmul signature must already carry the contract it was built
/// from: workgroup `(MATMUL_TILE, MATMUL_TILE, 1)`, the tile-grid dispatch,
/// left operand `M·K`, output `M·N`, and the grouped right operand
/// `groups·K·N`.
fn signature_matches_grouped_matmul(
    signature: &MirKernelSignature,
    dispatch_x: u64,
    dispatch_y: u64,
    shapes: MatMulShapes,
    groups: u64,
) -> bool {
    matmul_workgroup_matches(signature)
        && signature.dispatch_size.x == dispatch_x
        && signature.dispatch_size.y == dispatch_y
        && signature.dispatch_size.z == 1
        && signature.input.element_count == shapes.m.saturating_mul(shapes.k)
        && signature.output.element_count == shapes.m.saturating_mul(shapes.n)
        && signature.extra_inputs.len() == 1
        && signature.extra_inputs[0].element_count
            == groups.saturating_mul(shapes.k).saturating_mul(shapes.n)
}

/// Require the flat state-space recipe's 1D launch and equal input/output element counts.
///
/// `extent` is the contract's already-flattened sequence-by-channel/state count. Extra inputs
/// are intentionally not inspected by this predicate.
fn signature_matches_ssm_extent(signature: &MirKernelSignature, extent: u64) -> bool {
    signature.workgroup.x == TRANSPOSE_WORKGROUP_X
        && signature.workgroup.y == 1
        && signature.workgroup.z == 1
        && signature.dispatch_size.x == extent
        && signature.dispatch_size.y == 1
        && signature.dispatch_size.z == 1
        && signature.input.element_count == extent
        && signature.output.element_count == extent
}

/// The transpose signature must already carry the contract it was built
/// from: `apply_collection_op_contract` sets workgroup
/// `(TRANSPOSE_WORKGROUP_X, 1, 1)`, dispatch `(M·N, 1, 1)`, and the input and
/// output buffers each hold the flat `M·N` element count (the transposed
/// `[N,M]` tensor has the same element count as the `[M,N]` source).
fn signature_matches_transpose(signature: &MirKernelSignature, m: u64, n: u64) -> bool {
    let count = m.saturating_mul(n);
    signature.workgroup.x == TRANSPOSE_WORKGROUP_X
        && signature.workgroup.y == 1
        && signature.workgroup.z == 1
        && signature.dispatch_size.x == count
        && signature.dispatch_size.y == 1
        && signature.dispatch_size.z == 1
        && signature.input.element_count == count
        && signature.output.element_count == count
}

/// The batched transpose signature cross-check uses the same
/// elementwise-style 1D contract over the batch-folded thread count, with
/// the input/output resources carrying the operands' full `batch·M·N`
/// extents and the carried batch agreeing with the input's own count.
fn signature_matches_batched_transpose(
    signature: &MirKernelSignature,
    batch: u64,
    m: u64,
    n: u64,
) -> bool {
    let Some(count) = batch.checked_mul(m).and_then(|count| count.checked_mul(n)) else {
        return false;
    };
    signature.workgroup.x == TRANSPOSE_WORKGROUP_X
        && signature.workgroup.y == 1
        && signature.workgroup.z == 1
        && signature.dispatch_size.x == count
        && signature.dispatch_size.y == 1
        && signature.dispatch_size.z == 1
        && signature.input.element_count == count
        && signature.output.element_count == count
}

/// The transformer-recipe signature cross-check: the input and output
/// buffers must carry the flattened input and output dims of the recipe
/// (the shape facts the ABI's generic 1D contract produces for these ops).
///
/// Workgroup and dispatch are deliberately not pinned here: this predicate
/// checks resource extents only. Launch contracts and backend row-wise
/// thread mapping are separate obligations.
fn signature_matches_transformer_counts(
    signature: &MirKernelSignature,
    input_count: u64,
    output_count: u64,
) -> bool {
    signature.input.element_count == input_count && signature.output.element_count == output_count
}

/// Resolve the runtime row-op class after checking both primary resource markers.
///
/// A temporary input is refused because these bodies need a raw operand buffer. Otherwise,
/// `RowMapped` is selected only when the recipe writes the signature's whole output local
/// and `result_only_returned` finds no consumer beyond plain forwards and return (or no reads).
/// That helper also checks at-most-once writes along the forwarding chain. Failure of the
/// optimization test selects `Generic1D`, not `None`. This helper does not resolve typed axes,
/// inspect extent resources, or prove that the primary input resource is the call's operand;
/// its caller supplies those coherent shape and signature facts.
fn runtime_rowop_dims(
    signature: &MirKernelSignature,
    function: &MirFunction,
    op: MirCollectionOp,
    typed_dims: &[Dim],
) -> Option<RowOpDims> {
    if !signature.input.is_runtime_shaped() || !signature.output.is_runtime_shaped() {
        return None;
    }
    let shape = runtime_row_shape(signature, typed_dims)?;
    let operand = transformer_statement_args(function, op)?.first()?;
    if matches!(operand, MirOperand::Temp(_))
        || matches!(operand, MirOperand::Place(place) if matches!(place.base, MirPlaceBase::Temp(_)))
    {
        // The runtime row bodies consume a raw operand buffer, not an
        // elementwise-produced temporary; retain the caller's typed issue.
        return None;
    }
    let destination = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find(|statement| crate::collection_ops::statement_collection_op(statement) == Some(op))
        .and_then(crate::read_analysis::statement_destination_place);
    // Assigning a whole row to one lane changes when other lanes can observe its stores.
    // Without synchronization, only a result with no same-kernel computation reading it
    // can use that mapping; all other admitted results retain the per-element body.
    // The result may reach the output through plain forwards: `out ⇇ x.softmax()` lowers to
    // `t = softmax(x); out = t`, and `return x.softmax()` returns the temp.
    let row_mapped = destination.as_ref().is_some_and(|destination| {
        destination.projections.is_empty()
            && crate::result_use::result_ends_as_output(
                function,
                destination,
                signature.output.source_local,
            )
    });
    Some(RowOpDims::runtime(
        if row_mapped {
            RowOpClass::RowMapped
        } else {
            RowOpClass::Generic1D
        },
        shape,
    ))
}

/// The per-axis extents of a runtime row operation's input: each typed axis as a literal or as
/// launch-bound, and every launch-bound axis bound by the signature's `TensorAxisExtent` resource
/// of the primary input at that axis. A launch-bound axis with no such resource is a signature that
/// does not describe the kernel it was built for, so no plan is built over it.
fn runtime_row_shape(signature: &MirKernelSignature, typed_dims: &[Dim]) -> Option<RowShape> {
    use crate::abi::MirKernelResourceKind;
    let axes: Vec<PlanDim> = typed_dims
        .iter()
        .enumerate()
        .map(|(axis, dim)| match dim {
            Dim::Literal(value) => Some(PlanDim::Literal(*value)),
            Dim::Runtime => {
                let bound = signature.extra_inputs.iter().any(|resource| {
                    resource.kind
                        == MirKernelResourceKind::TensorAxisExtent {
                            tensor_binding: signature.input.binding,
                            axis: u32::try_from(axis).unwrap_or(u32::MAX),
                        }
                });
                bound.then_some(PlanDim::Runtime)
            }
        })
        .collect::<Option<_>>()?;
    RowShape::new(&axes)
}

/// The precision a row operation computes in, from its receiver's element type: `f64` for an
/// `f64` tensor, `f32` for every other element.
fn row_precision(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    receiver: &MirOperand,
) -> ComputePrecision {
    let element = crate::local_ty::operand_ty(function, receiver)
        .and_then(|ty| crate::abi::tensor_element_type(ty, validation))
        .and_then(|element| validation.layouts.layout_for_type(element).ok());
    match element.map(|layout| layout.kind) {
        Some(MirLayoutKind::Scalar(MirScalarLayout::F64)) => ComputePrecision::F64,
        _ => ComputePrecision::F32,
    }
}

/// Resolve a normalization's epsilon operand: a float literal rounded once to the program's
/// precision, or a scalar local (dynamic).
///
/// A literal must be finite and positive after rounding; `allow_zero` also admits a literal
/// zero (layer normalization). A literal that rounds to zero (underflow) or past the finite range
/// is refused, as is a nonliteral operand that is not a scalar local.
fn row_epsilon(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    receiver: &MirOperand,
    epsilon: &MirOperand,
    allow_zero: bool,
) -> Option<PlanEpsilon> {
    match literal_const_operand(function, epsilon) {
        Some(MirConstant::Float(value)) => {
            // A zero is one zero, whatever its sign.
            let value = if value == 0.0 { 0.0 } else { value };
            let epsilon =
                PlanEpsilon::literal(value, row_precision(function, validation, receiver));
            let rounded = epsilon.value()?;
            let admitted = rounded.is_finite()
                && if allow_zero {
                    value >= 0.0 && (value == 0.0 || rounded > 0.0)
                } else {
                    rounded > 0.0
                };
            admitted.then_some(epsilon)
        }
        Some(_) => None,
        None => {
            let epsilon_local = crate::read_analysis::operand_local(epsilon)?;
            let epsilon_ty = crate::local_ty::local_ty(function, epsilon_local)?;
            validation
                .layouts
                .layout_for_type(epsilon_ty)
                .is_ok_and(|layout| matches!(layout.kind, MirLayoutKind::Scalar(_)))
                .then_some(PlanEpsilon::Dynamic)
        }
    }
}

/// `RowOpDims::Runtime` makes the legacy scalar row/width fields dormant;
/// zero records that the corresponding literal extent is unavailable rather
/// than fabricating a launch-time value.
fn literal_dim_or_zero(dim: Dim) -> u64 {
    match dim {
        Dim::Literal(value) => value,
        Dim::Runtime => 0,
    }
}

/// Resolve the batched row-softmax facts from the softmax
/// statement's own typed facts. `dims` are the softmax operand's literal
/// dims (rank 3-4, already count-checked against the signature): the
/// leading head/query axes fold into the batch (the row count), the last
/// axis is the row width, and the additive-idiom mask — when the operand
/// is the `(scores + mask)` temp — rides the plan as an operand fact
/// cross-checked against the signature's own resources. A rank-3/4
/// operand that is a non-additive elementwise temp fails closed because
/// the batched recipe requires raw buffers.
fn batched_row_softmax_plan(
    signature: &MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    dims: &[u64],
    axis: u64,
) -> Option<CollectionKernelPlan> {
    let width = *dims.last()?;
    let batch = dims[..dims.len() - 1]
        .iter()
        .copied()
        .try_fold(1_u64, u64::checked_mul)?;
    if batch == 0 || width == 0 {
        return None;
    }
    let args = transformer_statement_args(function, MirCollectionOp::TensorSoftmax)?;
    let operand = args.first()?;
    let operand_is_temp = match operand {
        MirOperand::Temp(_) => true,
        MirOperand::Place(place) => matches!(place.base, MirPlaceBase::Temp(_)),
        _ => false,
    };
    // A plain local operand is the unmasked batched softmax; a temp
    // operand must be the additive `(scores + mask)` idiom (anything else
    // fails closed because the batched recipe requires raw buffers).
    let mask = if operand_is_temp {
        Some(batched_softmax_mask_facts(
            signature, function, validation, dims, operand,
        )?)
    } else {
        None
    };
    Some(CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
        dims: RowOpDims::Literal { rows: batch, width },
        axis,
        batched: Some(RowSoftmaxBatch { batch, width, mask }),
    }))
}

/// The additive-mask operand facts of a batched softmax whose operand is
/// the `(scores + mask)` temp: the mask dims must satisfy the broadcast
/// law and the signature must carry both addend buffers at their own
/// extents: the resource for each addend local must exist, be read-only,
/// and hold exactly the addend's element count.
/// `None` fails closed.
fn batched_softmax_mask_facts(
    signature: &MirKernelSignature,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    score_dims: &[u64],
    operand: &MirOperand,
) -> Option<RowSoftmaxMask> {
    let (scores_local, mask_local, count) =
        softmax_additive_mask_locals(function, operand, validation)?;
    let addends = additive_mask_add_args(function, operand)?;
    let receiver_dims = transformer_operand_dims(function, &addends[0], validation)?;
    if receiver_dims.as_slice() != score_dims {
        return None;
    }
    let total = dims_product(score_dims)?;
    // Both addend locals must resolve to read-only kernel
    // resources holding exactly their own element counts.
    let resource_count = |local: MirLocalId, expected: u64| {
        signature.resources().any(|resource| {
            resource.source_local == Some(local)
                && resource.access == MirKernelResourceAccess::Read
                && resource.element_count == expected
        })
    };
    if !resource_count(scores_local, total) || !resource_count(mask_local, count) {
        return None;
    }
    Some(RowSoftmaxMask { count })
}

/// Recover `(scores_local, mask_local, mask_count)` for the additive softmax input.
///
/// Local IDs belong to `function`; `validation` must contain its matching tensor types.
/// The input must name a temporary/place produced by a two-argument `TensorAdd` whose score
/// operand is a whole local. A direct mask local must have a trailing-full-block broadcast
/// shape. An expanded mask must have one unprojected runtime-call producer in a single-block
/// function, the score result shape, and an exact `flat % mask_count` index mapping.
///
/// Returns `None` for an absent add, nonlocal base data, unsupported/ambiguous expansion, or
/// incompatible/overflowing mask shape. `mask_count` is positive on success. This helper
/// establishes operand geometry only, not read-only resource bindings or reaching-definition
/// order; callers must provide well-formed producer/use sequencing. Addend order matters:
/// the first argument is scores and the second is the mask; commuted additions are not
/// retried. The add producer is the first matching destination base, not a unique-writer
/// proof. In particular, single-block expansion admission still assumes initialization before
/// use rather than checking statement order.
///
/// # Panics
/// Type or shape-index IDs outside the supplied validation arenas can panic during tensor
/// shape or expansion lookup; callers must supply valid IDs from the matching arenas.
#[must_use]
pub fn softmax_additive_mask_locals(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> Option<(MirLocalId, MirLocalId, u64)> {
    let args = additive_mask_add_args(function, operand)?;
    let scores = operand_local_id(&args[0])?;
    let score_dims = transformer_operand_dims(function, &args[0], validation)?;
    if let Some(mask) = operand_local_id(&args[1]) {
        let mask_dims = transformer_operand_dims(function, &args[1], validation)?;
        return Some((scores, mask, mask_broadcast_count(&score_dims, &mask_dims)?));
    }
    // Expansion producers in other blocks need an explicit dominance proof.
    if function.blocks.len() != 1 {
        return None;
    }
    let mask_base = match &args[1] {
        MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => place.base.clone(),
        _ => return None,
    };
    let mut producer = None;
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let Some(destination) = crate::read_analysis::statement_destination_place(statement)
            && destination.base == mask_base
        {
            // Multiple definitions or projected writes need a dominance proof.
            if producer.is_some() || !destination.projections.is_empty() {
                return None;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            producer = Some(call);
        }
    }
    let call = producer?;
    let expansion = crate::tensor_expansion::TensorExpansion::for_call(function, call, validation)?;
    if expansion.result_shape != score_dims {
        return None;
    }
    let count = mask_broadcast_count(&score_dims, &expansion.source_shape)?;
    // Every non-singleton digit must occupy the same row-major stride as
    // the source. Together with the trailing-full-block shape law, this
    // proves the expansion's exact flat mapping is modulo source count.
    if expansion
        .index_terms()
        .iter()
        .any(|(_, target_stride, _, source_stride)| target_stride != source_stride)
    {
        return None;
    }
    Some((scores, operand_local_id(call.args.first()?)?, count))
}

/// Borrow the two args of the first `TensorAdd` writing the input operand's base.
///
/// Matching is by temporary/place base only: projections, reaching-definition
/// order, and argument locality are not checked here. `None` means no such
/// two-argument runtime call or an operand that cannot name a place base.
/// The caller must establish that this producer supplies the softmax input.
fn additive_mask_add_args<'a>(
    function: &'a MirFunction,
    operand: &MirOperand,
) -> Option<&'a [MirOperand]> {
    let destination_base = match operand {
        MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
        MirOperand::Place(place) => place.base.clone(),
        _ => return None,
    };
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic: crate::MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                        args,
                        ..
                    },
            } = &statement.kind
            else {
                continue;
            };
            if destination.base == destination_base && args.len() == 2 {
                return Some(args);
            }
        }
    }
    None
}

/// The local id of a plain local-place operand (`None` for temps,
/// constants, and projected places — the additive idiom's addends are
/// plain locals by construction).
fn operand_local_id(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Local(local) if place.projections.is_empty() => Some(local),
            _ => None,
        },
        _ => None,
    }
}

/// Mask dimensions must form a trailing block of full score dimensions.
///
/// Right-aligned leading ones broadcast; every dimension from the first
/// non-one onward must equal its aligned score dimension. This lets the
/// recipe use `mask[flat % count]` instead of a general broadcast index map.
/// Returns a positive mask count, or `None` for an empty/rank-incompatible
/// mask, a geometry disagreement, a zero count, or product overflow.
fn mask_broadcast_count(score_dims: &[u64], mask_dims: &[u64]) -> Option<u64> {
    if mask_dims.is_empty() || mask_dims.len() > score_dims.len() {
        return None;
    }
    let offset = score_dims.len() - mask_dims.len();
    let cutoff = mask_dims
        .iter()
        .position(|&dim| dim != 1)
        .unwrap_or(mask_dims.len());
    for (index, &dim) in mask_dims.iter().enumerate() {
        if index >= cutoff && dim != score_dims[offset + index] {
            return None;
        }
    }
    mask_dims
        .iter()
        .copied()
        .try_fold(1_u64, u64::checked_mul)
        .filter(|count| *count > 0)
}

/// Read literal tensor dimensions and the recipe axis from the first matching call.
///
/// Sum-axis accepts ranks 1-2 and an in-range integer const axis. Softmax accepts ranks 1-4
/// and selects the last axis. Layer norm and RMS norm accept ranks 1-2 with a last-axis const;
/// only layer norm checks epsilon/affine facts here. `RoPE` accepts ranks 1-2; gather and causal
/// softmax require rank 2. Their additional operand facts are checked by their plan builders.
///
/// Returns `None` for an unsupported operation, absent tensor type, any runtime extent, or a
/// failed rank/const constraint. Call arity must already be validated before indexing args.
pub(crate) fn transformer_recipe_shape(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<(Vec<u64>, u64)> {
    match op {
        MirCollectionOp::TensorSumAxis => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSumAxis)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = const_non_negative(args.get(1)?)?;
            if axis >= rank as u64 {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorSoftmax => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSoftmax)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            // Rank 1-4: batched softmax carries leading
            // head/query axes over the same last-axis row law; rank 5+
            // stays outside the admitted surface.
            if rank == 0 || rank > 4 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorLayerNorm => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            // The row recipe has only a last-axis width; accepting another axis would
            // give the same launch geometry a different normalization meaning.
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            let typed_dims: Vec<Dim> = dims.iter().copied().map(Dim::Literal).collect();
            layer_norm_const_facts(function, validation, &typed_dims, axis)?;
            Some((dims, axis))
        }
        MirCollectionOp::TensorRmsNorm => {
            // RMSNorm normalizes over the last axis (row-wise,
            // like softmax/layer-norm); the const axis must agree.
            let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf => {
            // RoPE rotates on the last axis. Pairing is a plan fact
            // (`rotate_half`); the shape contract is shared.
            let args = transformer_statement_args(function, op)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorCausalMaskedSoftmax => {
            // The causal masked-row softmax consumes a rank-2 causal
            // score matrix `[rows, cols]`.
            let args =
                transformer_statement_args(function, MirCollectionOp::TensorCausalMaskedSoftmax)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            if dims.len() != 2 {
                return None;
            }
            Some((dims, 1))
        }
        MirCollectionOp::TensorGather => {
            // The row-gather table is a rank-2 `[V, D]` tensor; the
            // id count resolves separately from the return-type dims (the
            // shape facts the plan pass cross-checks).
            let args = transformer_statement_args(function, MirCollectionOp::TensorGather)?;
            let dims = transformer_operand_dims(function, &args[0], validation)?;
            if dims.len() != 2 {
                return None;
            }
            Some((dims, 1))
        }
        _ => None,
    }
}

/// Read row-recipe dimensions while retaining `Dim::Runtime` and resolve the last axis.
///
/// Softmax admits ranks 1-4, layer norm/RMS norm ranks 1-2 with an agreeing const axis, and
/// causal softmax rank 2. Layer norm also checks epsilon and affine operands. Other recipes
/// use the literal helper instead. `None` means an unsupported op, unavailable type facts,
/// or a failed rank/const constraint, not an empty shape. Call arity must already be valid;
/// runtime softmax ranks 3-4 are refused later by the public plan constructor.
pub(crate) fn transformer_recipe_shape_typed(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
) -> Option<(Vec<Dim>, u64)> {
    match op {
        MirCollectionOp::TensorSoftmax => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorSoftmax)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            // Rank 1-4: the same shape surface the literal helper
            // admits.
            if rank == 0 || rank > 4 {
                return None;
            }
            Some((dims, (rank - 1) as u64))
        }
        MirCollectionOp::TensorLayerNorm => {
            let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            // A runtime extent changes the width's value, not which axis is normalized.
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            layer_norm_const_facts(function, validation, &dims, axis)?;
            Some((dims, axis))
        }
        MirCollectionOp::TensorRmsNorm => {
            // Keep the same last-axis law as the literal RMS norm recipe.
            let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            let rank = dims.len();
            if rank == 0 || rank > 2 {
                return None;
            }
            let axis = (rank - 1) as u64;
            if const_non_negative(args.get(1)?)? != axis {
                return None;
            }
            Some((dims, axis))
        }
        MirCollectionOp::TensorCausalMaskedSoftmax => {
            // The causal masked-row softmax consumes a score matrix, or (ranks 3-4)
            // a batch of them over leading head axes; the last axis is the row.
            let args =
                transformer_statement_args(function, MirCollectionOp::TensorCausalMaskedSoftmax)?;
            let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
            if !(2..=4).contains(&dims.len()) {
                return None;
            }
            let axis = (dims.len() - 1) as u64;
            Some((dims, axis))
        }
        _ => None,
    }
}

/// Resolve layer norm's epsilon and check optional rank-1 affine peers.
///
/// The call must have three to five args. A literal epsilon must be a float, nonnegative,
/// and finite after rounding to the program's precision; positive underflow is refused. A
/// nonliteral epsilon must name a scalar local (dynamic; a literal zero is a literal). Gamma and
/// beta, when present, must have extent-compatible rank-1 types. Returns `None` on any failed
/// fact.
fn layer_norm_const_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    dims: &[Dim],
    axis: u64,
) -> Option<PlanEpsilon> {
    let args = transformer_statement_args(function, MirCollectionOp::TensorLayerNorm)?;
    let epsilon = super::RowCall::of(MirCollectionOp::TensorLayerNorm, args)?.epsilon?;
    let epsilon = row_epsilon(function, validation, args.first()?, epsilon, true)?;
    let norm_index = usize::try_from(axis)
        .ok()
        .filter(|index| *index < dims.len())?;
    let norm_extent = dims[norm_index];
    for affine in args.iter().skip(3) {
        let affine_ty = crate::local_ty::operand_local_ty(function, affine)?;
        let affine_dims = crate::tensor_type::tensor_dims(affine_ty, validation).ok()?;
        if affine_dims.len() != 1 || !affine_extent_agrees(affine_dims[0], norm_extent) {
            return None;
        }
    }
    Some(epsilon)
}

/// Test whether an affine extent can match the normalization width.
///
/// Literal pairs must be equal. Any affine extent is accepted against a runtime width for
/// launch-time reconciliation; a runtime peer against a literal width is refused.
fn affine_extent_agrees(affine: Dim, norm: Dim) -> bool {
    match (affine, norm) {
        (Dim::Literal(affine), Dim::Literal(norm)) => affine == norm,
        (Dim::Literal(_) | Dim::Runtime, Dim::Runtime) => true,
        (Dim::Runtime, Dim::Literal(_)) => false,
    }
}

/// Whether `place` names the whole temporary `temp` (no projections).
fn is_whole_temp_place(place: &MirPlace, temp: MirTempId) -> bool {
    place.projections.is_empty() && place.base == MirPlaceBase::Temp(temp)
}

/// Whether `statement` writes the whole temporary `temp` as a destination
/// (const/non-const `Assign`, call destination, or construct destination).
fn statement_writes_whole_temp(statement: &MirStatement, temp: MirTempId) -> bool {
    match &statement.kind {
        MirStatementKind::Assign { place, .. } => is_whole_temp_place(place, temp),
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => destination
            .as_ref()
            .is_some_and(|place| is_whole_temp_place(place, temp)),
        MirStatementKind::Construct { destination, .. } => is_whole_temp_place(destination, temp),
    }
}

/// Whether `terminator` writes the whole temporary `temp` as a destination
/// or error place. `TryCall` is the only terminator that writes places.
fn terminator_writes_whole_temp(terminator: &MirTerminatorKind, temp: MirTempId) -> bool {
    match terminator {
        MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } => {
            is_whole_temp_place(error_place, temp)
                || destination
                    .as_ref()
                    .is_some_and(|place| is_whole_temp_place(place, temp))
        }
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Branch { .. }
        | MirTerminatorKind::Switch { .. }
        | MirTerminatorKind::Unreachable => false,
    }
}

/// Clone a direct constant or the constant assigned to a whole temporary.
///
/// A temporary must have exactly one whole-temp statement writer, a constant `Assign`, and
/// no whole-temp `TryCall` destination/error write anywhere in `function`. Other whole-temp
/// writers, multiple definitions, projected input operands, locals, and unresolved values
/// return `None`; this is not constant folding or expression evaluation.
///
/// The scan does not establish dominance, initialization at the use, or absence of projected
/// writes into the temporary. Callers must already know that the unique whole-temp assignment
/// is the operand's value, as for frontend literal materialization. IDs are function-local.
/// A direct constant is cloned immediately, without inspecting `function`; an otherwise
/// eligible temporary with no writer returns `None`. Only a direct constant RHS is recognized:
/// chains of temporary copies and arithmetic are not followed. All constant kinds are returned
/// as stored; numeric range and operation-specific constraints belong to the caller.
#[must_use]
pub fn literal_const_operand(function: &MirFunction, operand: &MirOperand) -> Option<MirConstant> {
    if let MirOperand::Constant(constant) = operand {
        return Some(constant.clone());
    }
    let temp = match operand {
        MirOperand::Temp(temp) => *temp,
        MirOperand::Place(place) if place.projections.is_empty() => {
            let MirPlaceBase::Temp(temp) = place.base else {
                return None;
            };
            temp
        }
        _ => return None,
    };
    let mut found = None;
    for block in &function.blocks {
        for statement in &block.statements {
            if !statement_writes_whole_temp(statement, temp) {
                continue;
            }
            // Any whole-temp writer must be the one constant assign; a call
            // destination, construct destination, or non-const assign fails
            // closed.
            let MirStatementKind::Assign { value, .. } = &statement.kind else {
                return None;
            };
            let MirValueKind::Operand(MirOperand::Constant(constant)) = &value.kind else {
                return None;
            };
            if found.is_some() {
                return None;
            }
            found = Some(constant);
        }
        if terminator_writes_whole_temp(&block.terminator.kind, temp) {
            return None;
        }
    }
    found.cloned()
}

/// Resolve literal-shape RMS norm's epsilon, normalization width, and gamma source local.
///
/// The four-argument call must provide a literal float that stays positive and finite when
/// rounded to the program's precision, or a scalar-local dynamic epsilon. Gamma must be a local rank-1 tensor
/// with exactly the literal normalization width. `None` means a failed operand/type/extent
/// check; the caller separately verifies gamma's signature resource.
fn rms_norm_const_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    dims: &[u64],
    axis: u64,
) -> Option<(PlanEpsilon, u64, MirLocalId)> {
    let args = transformer_statement_args(function, MirCollectionOp::TensorRmsNorm)?;
    let call = super::RowCall::of(MirCollectionOp::TensorRmsNorm, args)?;
    let (epsilon, gamma) = (call.epsilon?, call.gamma?);
    let epsilon = row_epsilon(function, validation, call.input, epsilon, false)?;
    let norm_index = usize::try_from(axis)
        .ok()
        .filter(|index| *index < dims.len())?;
    let norm_dim = dims[norm_index];
    // Gamma must scale each coordinate of the normalized row; any other
    // rank or width would require a different indexing recipe.
    let gamma_ty = crate::local_ty::operand_local_ty(function, gamma)?;
    let Ok(gamma_dims) = crate::tensor_type::tensor_literal_dims(gamma_ty, validation) else {
        return None;
    };
    if gamma_dims.len() != 1 || gamma_dims[0] != norm_dim {
        return None;
    }
    let gamma_local = crate::read_analysis::operand_local(gamma)?;
    Some((epsilon, norm_dim, gamma_local))
}

/// Resolve `(position, rotated_width, row_width, per_row, rows)` for a literal `RoPE` call.
///
/// Position must be a direct nonnegative integer const, and rotated width a positive even
/// const no larger than the selected axis. The fourth operand must be a local tensor with
/// literal shape `[rows, rotated_width / 2, 3]`, where rows is the leading-dimension product.
/// `per_row` is always true: only per-row tables are constructed here. Unsupported ops or
/// failed operand/table checks return `None`; dimension products must fit `u64`.
fn rope_plan_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    op: MirCollectionOp,
    dims: &[u64],
    axis: u64,
) -> Option<(u64, u64, u64, bool, u64)> {
    if !op.is_rope() {
        return None;
    }
    let args = transformer_statement_args(function, op)?;
    if args.len() != 4 {
        return None;
    }
    let pos = const_non_negative(args.get(1)?)?;
    let dim = const_non_negative(args.get(2)?)?;
    if dim == 0 || !dim.is_multiple_of(2) {
        return None;
    }
    let axis_index = usize::try_from(axis)
        .ok()
        .filter(|index| *index < dims.len())?;
    let width = dims[axis_index];
    if dim > width {
        return None;
    }
    let table_local = crate::read_analysis::operand_local(args.get(3)?)?;
    let table_ty = crate::local_ty::local_ty(function, table_local)?;
    let table_dims = crate::tensor_type::tensor_literal_dims(table_ty, validation).ok()?;
    let expected_rows = dims
        .iter()
        .take(dims.len().saturating_sub(1))
        .copied()
        .product::<u64>();
    let expected_pairs = dim / 2;
    if table_dims != [expected_rows, expected_pairs, 3] {
        return None;
    }
    // Only the per-row table shape is admitted above. Preserve that fact
    // explicitly so consumers need not infer table addressing from `pos`.
    Some((pos, dim, width, true, expected_rows))
}

/// Read a direct nonnegative integer constant as a tensor axis or rotary-embedding fact.
///
/// Negative signed constants, noninteger constants, and every nonconstant operand return
/// `None`. Unlike epsilon resolution, this does not follow a materialized temporary.
fn const_non_negative(operand: &MirOperand) -> Option<u64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) => u64::try_from(*value).ok(),
        MirOperand::Constant(MirConstant::UInt(value)) => Some(*value),
        _ => None,
    }
}

/// Resolve table rows/columns and id count from the first gather's typed operands and result.
///
/// The table must be rank 2 with no literal zero extent; the result must be `[T, D]` with a
/// column extent agreeing with the table. The ids must be rank 1 and agree with result rows.
/// Extent pairs must both be runtime or equal literals; mixed pairs are refused. The id count
/// comes directly from the result's first axis, not division by the table width.
///
/// Returns `None` on missing or disagreeing type facts. Each extent becomes [`PlanDim::Literal`]
/// or [`PlanDim::Runtime`]; resource counts are checked separately. This helper does not inspect
/// id values, and literal zero id/result rows are left for static plan validation.
fn gather_recipe_facts(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<(PlanDim, PlanDim, PlanDim)> {
    let args = transformer_statement_args(function, MirCollectionOp::TensorGather)?;
    let dims = transformer_operand_dims_typed(function, &args[0], validation)?;
    if dims.len() != 2 || dims.contains(&Dim::Literal(0)) {
        return None;
    }
    let table_cols = dims[1];
    let return_dims = transformer_statement_return_dims_typed(
        function,
        MirCollectionOp::TensorGather,
        validation,
    )?;
    if return_dims.len() != 2 || !dims_agree(return_dims[1], table_cols) {
        return None;
    }
    // The ids are a `tensor<u32, [n]>` whose own extent is the row
    // count, so it must agree with the return rows (the extent travels with
    // the value); a disagreeing pair fails closed.
    let ids_dims = transformer_operand_dims_typed(function, &args[1], validation)?;
    if ids_dims.len() != 1 || !dims_agree(ids_dims[0], return_dims[0]) {
        return None;
    }
    Some((
        plan_dim(dims[0]),
        plan_dim(table_cols),
        plan_dim(return_dims[0]),
    ))
}

/// Carry a shape extent onto the plan: a literal number stays a
/// [`PlanDim::Literal`], a launch-bound extent becomes [`PlanDim::Runtime`].
fn plan_dim(dim: Dim) -> PlanDim {
    match dim {
        Dim::Literal(value) => PlanDim::Literal(value),
        Dim::Runtime => PlanDim::Runtime,
    }
}

/// Check one gather resource against the axes that determine its element count.
///
/// Any runtime extent requires the runtime-shaped marker; otherwise the count must equal
/// the literal product. Each resource is classified independently, just as in signature
/// construction: one runtime table axis need not make a literal id vector runtime-shaped.
/// The literal product saturates on overflow, so this is a count cross-check, not proof
/// that a literal allocation size is representable.
fn gather_count_matches_extents(
    resource: &crate::abi::MirKernelResource,
    extents: &[PlanDim],
) -> bool {
    if extents.iter().any(|extent| extent.is_runtime()) {
        return resource.is_runtime_shaped();
    }
    let product = extents
        .iter()
        .try_fold(1u64, |product, extent| {
            extent.literal().map(|value| product.saturating_mul(value))
        })
        .unwrap_or(u64::MAX);
    resource.element_count == product
}

/// Whether two paired extents agree: both literal and equal, or both bound at
/// run time. A literal-vs-runtime pair cannot be proven from the source, so it
/// fails closed rather than silently treating different shapes as a reshape.
fn dims_agree(left: Dim, right: Dim) -> bool {
    match (left, right) {
        (Dim::Literal(left), Dim::Literal(right)) => left == right,
        (Dim::Runtime, Dim::Runtime) => true,
        (Dim::Literal(_), Dim::Runtime) | (Dim::Runtime, Dim::Literal(_)) => false,
    }
}

/// The typed dims of the first statement carrying `op`'s return type (the
/// shape-transforming result the gather recipe sizes its output from).
fn transformer_statement_return_dims_typed(
    function: &MirFunction,
    op: MirCollectionOp,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<Dim>> {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement) != Some(op) {
                continue;
            }
            let MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { return_ty, .. },
                ..
            } = &statement.kind
            else {
                continue;
            };
            return tensor_dims(*return_ty, validation).ok();
        }
    }
    None
}

/// Borrow args of the first runtime call carrying `op`, in stored block/statement order.
///
/// `None` means no matching runtime call. A present empty argument slice is
/// not rejected; callers requiring operands rely on already-validated arity.
fn transformer_statement_args(
    function: &MirFunction,
    op: MirCollectionOp,
) -> Option<&[MirOperand]> {
    for block in &function.blocks {
        for statement in &block.statements {
            if crate::collection_ops::statement_collection_op(statement) != Some(op) {
                continue;
            }
            let MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { args, .. },
                ..
            } = &statement.kind
            else {
                continue;
            };
            return Some(args);
        }
    }
    None
}

/// Resolve literal tensor dimensions for an operand; any runtime extent gives `None`.
///
/// Missing local/temp type facts and nontensor types also return `None`;
/// literal extents, including zero, are copied without validation.
fn transformer_operand_dims(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<u64>> {
    transformer_operand_dims_typed(function, operand, validation)?
        .into_iter()
        .map(|dim| match dim {
            Dim::Literal(count) => Some(count),
            Dim::Runtime => None,
        })
        .collect()
}

/// Resolve tensor dimensions through local or temporary types, retaining `Dim::Runtime`.
///
/// Nonliteral shape entries are preserved as runtime-classified dimensions, not evaluated;
/// this classification alone does not prove that a launch extent resource exists.
///
/// IDs must belong to `function`, and `validation` must contain its type arena.
/// Missing base types or a failed tensor-type lookup return `None`. This uses
/// the base slot's type, not a separately derived projected-place type. Constants and
/// statement-defined `MirOperand::Value` inputs are not resolved by this helper.
pub(crate) fn transformer_operand_dims_typed(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> Option<Vec<Dim>> {
    // Additive softmax may read an elementwise temporary `(x + mask)`.
    // Its type lives in the temporary table, not the local-only lookup;
    // retain the same typed shape evidence for both operand forms.
    let ty = crate::local_ty::operand_local_ty(function, operand).or_else(|| {
        let temp = match operand {
            MirOperand::Temp(temp) => Some(*temp),
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Temp(temp) => Some(temp),
                MirPlaceBase::Local(_) => None,
            },
            _ => None,
        }?;
        function
            .temps
            .iter()
            .find(|entry| entry.id == temp)
            .map(|entry| entry.ty)
    })?;
    crate::tensor_type::tensor_dims(ty, validation).ok()
}

/// The flattened element count of literal dimensions.
///
/// Empty dimensions or a product that does not fit `u64` return `None`:
/// a saturated count is not a real buffer size. Zero extents are retained
/// as `Some(0)` rather than rejected by this arithmetic helper.
pub(super) fn dims_product(dims: &[u64]) -> Option<u64> {
    if dims.is_empty() {
        return None;
    }
    dims.iter().copied().try_fold(1_u64, u64::checked_mul)
}

/// The flattened element count of the dims with `axis` removed — the output
/// shape of an axis reduction (`result rank = input rank - 1`; a rank-1
/// reduction over its only axis yields the scalar 1-element output).
/// An invalid/unrepresentable axis or product overflow returns `None`;
/// a zero extent outside the removed axis yields `Some(0)`.
pub(super) fn dims_without_axis_product(dims: &[u64], axis: u64) -> Option<u64> {
    let axis = usize::try_from(axis).ok()?;
    if axis >= dims.len() {
        return None;
    }
    dims.iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, &dim)| dim)
        .try_fold(1_u64, u64::checked_mul)
}

/// Return the producer-defined reduced-buffer projection for an axis reduction.
///
/// `axis_extent` is `dims[axis]`; `inner_stride` is the product after that axis, or one for
/// the last axis. Consumers carry these facts rather than reconstructing an index map from
/// a flat count. An invalid/unrepresentable axis returns `None`. The stride product saturates
/// on overflow; callers needing an exact projection must ensure that this suffix product
/// fits `u64` before calling.
pub(crate) fn axis_reduction_projection(
    dims: &[u64],
    axis: u64,
) -> Option<crate::abi::ReducedProjection> {
    let axis = usize::try_from(axis).ok()?;
    if axis >= dims.len() {
        return None;
    }
    let mut inner_stride = 1u64;
    for &dim in &dims[axis + 1..] {
        inner_stride = inner_stride.saturating_mul(dim);
    }
    Some(crate::abi::ReducedProjection {
        axis_extent: dims[axis],
        inner_stride,
    })
}
