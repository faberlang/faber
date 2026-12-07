//! Static structural checks and structured refusals for collection-kernel recipes.
//!
//! `CollectionKernelPlan::validate` in `build.rs` dispatches to these borrowed-plan checks; that
//! dispatcher handles grid-reduction and prefix-scan capacities directly. This module owns
//! [`PlanValidationError`] and its human-readable rendering, not recipe construction, MIR body
//! validation, type-arena validation, or backend admission. A successful check is not a
//! `ValidatedMir` token and does not replace the ordinary MIR validation boundary.
//!
//! Inputs are recipe records from `plan.rs`, with no arenas or signature passed to these helpers.
//! Signature/resource/shape coherence must therefore come from the producer and the matching
//! launch context. Checks stop at the first error in call order and leave the plan unchanged.
//! Barrier checks examine the first phase and phase counts, not actual CFG dominance or uniform
//! execution; the conservative memory ceiling applies to each buffer, not their combined size.
//! The dispatcher skips RMS-normalization and causal-softmax literal extent checks for runtime
//! plans. Passing static validation does not establish positive bound runtime dimensions.
//!
//! Errors carry counts and logical buffer names, not source spans. No diagnostics, file access,
//! external tools, or device launches occur; some errors allocate an owned buffer-name string.
//! The caller decides how to report or refuse a plan. Continue at `build.rs` for construction
//! and dispatch, `device_program_plans/launch.rs` for carried launch facts, and
//! `device_program/launch_geometry.rs` for shape-dependent launch checks. Focused positive and
//! malformed-plan cases live in `kernel_plan_test.rs`.

use super::plan::{
    AxisReductionPlan, BarrierPhase, BarrierPoint, CausalMaskedSoftmaxPlan, DistributedSumPlan,
    GatherPlan, GroupedMatMulPlan, MatMulPlan, PermutePlan, PlanDim, QuantizedMatMulPlan, ReduceOp,
    ReductionPlan, RmsNormalizationPlan, RopePlan, RowSoftmaxPlan, SharedMemoryLayout,
    SsmConv1dPlan, SsmScanPlan, TransposePlan, WORKGROUP_SHARED_MEMORY_LIMIT_BYTES,
};
use std::fmt;

/// Check scatter-add's retained shape and element-carrier laws.
///
/// IDs may be empty, while destination rows and row width must be positive when literal. Paired
/// extents are accepted only when both sides are the same literal or both are launch-bound.
pub(crate) fn validate_scatter_add_plan(plan: &super::plan::ScatterAddPlan) -> bool {
    fn paired(left: PlanDim, right: PlanDim) -> bool {
        match (left, right) {
            (PlanDim::Literal(left), PlanDim::Literal(right)) => left == right,
            (PlanDim::Runtime, PlanDim::Runtime) => true,
            _ => false,
        }
    }
    let positive = |dim: PlanDim| !matches!(dim, PlanDim::Literal(0));
    paired(plan.id_count, plan.update_rows)
        && paired(plan.update_cols, plan.result_cols)
        && positive(plan.result_rows)
        && positive(plan.result_cols)
        // The MIR/KIR plan admits a signed i32 carrier: the lowering's id bounds
        // check covers it. The device wire image is u32 only, enforced by
        // `WireScatterAddFacts` -> plan conversion and wire admission.
        && matches!(
            plan.ids_layout,
            radix_mir::MirScalarLayout::U32 | radix_mir::MirScalarLayout::I32
        )
        && matches!(
            plan.element_layout,
            radix_mir::MirScalarLayout::F16
                | radix_mir::MirScalarLayout::Bf16
                | radix_mir::MirScalarLayout::F32
                | radix_mir::MirScalarLayout::F64
        )
}

/// Check the flat-reduction structure, returning the first failure.
///
/// Barrier shape precedes partial-count, per-buffer memory, and padding-range checks so a zero or
/// non-power-of-two workgroup is refused before dependent arithmetic. This does not verify one
/// shared slot per lane, slot width, buffer identity, or emitted memory accesses.
///
/// # Errors
///
/// Returns [`PlanValidationError`] for invalid workgroup/barriers, mismatched partial
/// count, an oversized shared buffer, or zero/uncovered source length. The plan is not mutated.
pub(super) fn validate_reduction_plan(plan: &ReductionPlan) -> Result<(), PlanValidationError> {
    validate_barrier_dominance(plan)?;
    validate_output_write_exclusivity(plan)?;
    validate_shared_memory_sizing(&plan.shared_memory)?;
    validate_oob_padding_coverage(plan)?;
    Ok(())
}

/// Check the declared sum's tree floor and lane-width agreement.
///
/// A temporary sum-reduction record deliberately reuses the ordinary reduction checks so the
/// portable fallback has the same structural floor. Captured term-body locals and coordinate
/// binders are not inspected here and must remain coherent from MIR construction.
///
/// # Errors
///
/// Returns the first floor error, a lane-width mismatch, or a zero source length. In
/// current order the reduction floor already rejects zero length before the dedicated error is
/// reached.
pub(super) fn validate_distributed_sum_plan(
    plan: &DistributedSumPlan,
) -> Result<(), PlanValidationError> {
    let floor = ReductionPlan {
        op: ReduceOp::Sum,
        length: plan.length,
        workgroup_x: plan.workgroup_x,
        partials: plan.partials,
        shared_memory: plan.shared_memory.clone(),
        barriers: plan.barriers.clone(),
        oob_padding: plan.oob_padding,
    };
    validate_reduction_plan(&floor)?;
    if plan.thread.lane_width != plan.workgroup_x {
        return Err(PlanValidationError::DistributedSumLaneWidthMismatch {
            lane_width: plan.thread.lane_width,
            workgroup_x: plan.workgroup_x,
        });
    }
    if plan.length == 0 {
        return Err(PlanValidationError::DistributedSumZeroLength);
    }
    Ok(())
}

/// Check a tree schedule's entry phase and minimum phase counts, not a MIR CFG.
///
/// A positive power-of-two width needs `log2(workgroup_x)` halving steps. The first phase must
/// publish the cooperative load; at least that many reduction-step barriers must occur, and no
/// matmul-only phase is allowed. Extra load/step barriers are accepted. Actual placement in uniform
/// control flow and association with individual reads remain emitter obligations.
fn validate_barrier_dominance(plan: &ReductionPlan) -> Result<(), PlanValidationError> {
    if !plan.workgroup_x.is_power_of_two() {
        return Err(PlanValidationError::NonPowerOfTwoWorkgroup {
            workgroup_x: plan.workgroup_x,
        });
    }
    let tree_steps = plan.workgroup_x.trailing_zeros();
    let mut load_barriers = 0u32;
    let mut reduction_barriers = 0u32;
    let mut cross_recipe_barriers = 0u32;
    for point in &plan.barriers {
        match point.after {
            BarrierPhase::SharedMemoryLoad => load_barriers += 1,
            BarrierPhase::ReductionStep => reduction_barriers += 1,
            // A phase from another recipe cannot stand in for a tree-step barrier, even if
            // accepting it would make the total schedule long enough.
            BarrierPhase::InnerProductStep => cross_recipe_barriers += 1,
        }
    }
    if cross_recipe_barriers > 0 {
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::InnerProductStep,
            required_count: 0,
            present_count: cross_recipe_barriers,
        });
    }
    // This is a schedule-order approximation only. With the load barrier first, an emitter can
    // publish partials before its first tree read; the actual CFG is not available here.
    if plan.barriers.first()
        != Some(&BarrierPoint {
            after: BarrierPhase::SharedMemoryLoad,
        })
    {
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::SharedMemoryLoad,
            required_count: 1,
            present_count: load_barriers,
        });
    }
    if reduction_barriers < tree_steps {
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::ReductionStep,
            required_count: tree_steps,
            present_count: reduction_barriers,
        });
    }
    Ok(())
}

/// Require one partial slot per workgroup in the canonical reduction grid.
///
/// Each workgroup owns `output[workgroup_id.x]`; matching `ceil(length / workgroup_x)` preserves
/// that recipe's output shape. This count equality does not analyze stores in emitted code. The
/// zero-width branch makes the arithmetic total; the preceding barrier check rejects it.
fn validate_output_write_exclusivity(plan: &ReductionPlan) -> Result<(), PlanValidationError> {
    // A launch-bound length has no literal partial count to tile: the marker in `length` and
    // `partials` is a sentinel, not a number, so its arithmetic is skipped. Both counts must
    // carry the marker; a literal partial count beside a launch-bound length is incoherent.
    if plan.length == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        if plan.partials == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
            return Ok(());
        }
        return Err(PlanValidationError::OutputWriteExclusivity {
            output_slots: plan.partials,
            expected_partials: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        });
    }
    let workgroup_x = u64::from(plan.workgroup_x);
    let expected = if workgroup_x == 0 {
        0
    } else {
        plan.length.div_ceil(workgroup_x)
    };
    if plan.partials != expected {
        return Err(PlanValidationError::OutputWriteExclusivity {
            output_slots: plan.partials,
            expected_partials: expected,
        });
    }
    Ok(())
}

/// Bound one logical buffer's byte footprint by the conservative static ceiling.
///
/// Conversion/multiplication saturate instead of wrapping an oversized footprint into a small
/// allocation. This is a per-buffer test; zero width/count and the sum of multiple buffers are not
/// checked here. A zero-width or zero-slot buffer therefore has a zero computed footprint and
/// succeeds, even though the consuming recipe may require real storage.
fn validate_shared_memory_sizing(layout: &SharedMemoryLayout) -> Result<(), PlanValidationError> {
    let element_width = u64::try_from(layout.element_byte_width).unwrap_or(u64::MAX);
    let bytes = u64::from(layout.slot_count).saturating_mul(element_width);
    if bytes > WORKGROUP_SHARED_MEMORY_LIMIT_BYTES {
        return Err(PlanValidationError::SharedMemorySizing {
            buffer_name: layout.buffer_name.clone(),
            bytes,
            limit: WORKGROUP_SHARED_MEMORY_LIMIT_BYTES,
        });
    }
    Ok(())
}

/// Reject empty reduction domains and partial counts that do not tile the source.
///
/// The canonical body guards real accesses and folds only source indices below length. This check
/// establishes the launch-count relation, not physical memory safety or an operator's inactive-lane
/// identity. It does not inspect the padding tag or shared-memory slot count.
fn validate_oob_padding_coverage(plan: &ReductionPlan) -> Result<(), PlanValidationError> {
    // A launch-bound length is checked against the bound extent at launch, never by doing
    // arithmetic on the run-time-shaped marker here.
    if plan.length == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        if plan.workgroup_x == 0 || plan.partials != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
            return Err(PlanValidationError::OobPaddingCoverage {
                length: plan.length,
                workgroup_x: plan.workgroup_x,
                covered_until: 0,
            });
        }
        return Ok(());
    }
    let workgroup_x = u64::from(plan.workgroup_x);
    if workgroup_x == 0 || plan.length == 0 {
        return Err(PlanValidationError::OobPaddingCoverage {
            length: plan.length,
            workgroup_x: plan.workgroup_x,
            covered_until: 0,
        });
    }
    if plan.partials != plan.length.div_ceil(workgroup_x) {
        return Err(PlanValidationError::OobPaddingCoverage {
            length: plan.length,
            workgroup_x: plan.workgroup_x,
            covered_until: plan.partials.saturating_mul(workgroup_x),
        });
    }
    Ok(())
}

/// Check dense matmul geometry, batch counts, tiles, barriers, then literal extents.
///
/// The ordering rejects zero tile width before tile-dependent checks. Runtime plans retain
/// structural checks but skip literal M/K/N positivity; their bound dimensions belong to launch
/// validation. Duplicated `dims` literals, layouts, padding tags, and resource bindings are not
/// cross-checked here.
///
/// # Errors
///
/// Returns the first workgroup, batch, shared-memory, barrier, or literal-dimension error.
pub(super) fn validate_matmul_plan(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    validate_matmul_workgroup(plan)?;
    validate_matmul_batch_law(plan)?;
    validate_matmul_shared_memory(plan)?;
    validate_matmul_barrier_coverage(plan)?;
    validate_matmul_zero_dimension(plan)?;
    Ok(())
}

/// Require positive left/right batch counts and exact right-to-left divisibility.
///
/// Construction checks the typed prefix-axis sharing relation; this record carries only the
/// products, so divisibility cannot itself reestablish the original axis geometry.
fn validate_matmul_batch_law(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    if plan.batch == 0 || plan.right_batch == 0 || !plan.batch.is_multiple_of(plan.right_batch) {
        return Err(PlanValidationError::MatMulBatchLaw {
            batch: plan.batch,
            right_batch: plan.right_batch,
        });
    }
    Ok(())
}

/// Check only explicit batched-softmax row and mask counts.
///
/// `batched: None` succeeds without checking dimensions or the axis; construction owns those facts.
/// With a mask, the row-by-width product uses saturation, so divisibility is tested on that value
/// rather than proving a representable true product.
///
/// # Errors
///
/// Returns [`PlanValidationError::RowSoftmaxBatchLaw`] for zero rows/width, or a mask
/// count that is zero or does not divide the saturated output count.
pub(super) fn validate_row_softmax_plan(plan: &RowSoftmaxPlan) -> Result<(), PlanValidationError> {
    let Some(batch) = &plan.batched else {
        // No batch payload means there is no batch law to recheck. The constructor remains
        // responsible for the ordinary row shape and axis.
        return Ok(());
    };
    if batch.batch == 0 || batch.width == 0 {
        return Err(PlanValidationError::RowSoftmaxBatchLaw {
            batch: batch.batch,
            width: batch.width,
            mask_count: batch.mask.as_ref().map_or(0, |mask| mask.count),
        });
    }
    if let Some(mask) = &batch.mask {
        let total = batch.batch.saturating_mul(batch.width);
        if mask.count == 0 || !total.is_multiple_of(mask.count) {
            return Err(PlanValidationError::RowSoftmaxBatchLaw {
                batch: batch.batch,
                width: batch.width,
                mask_count: mask.count,
            });
        }
    }
    Ok(())
}

/// Check the retained permutation map, size and linear index domain.
pub(super) fn validate_permute_plan(plan: &PermutePlan) -> Result<(), PlanValidationError> {
    let mut seen = vec![false; plan.dims.len()];
    let valid_map = !seen.is_empty()
        && seen.len() <= u8::MAX as usize
        && plan.map.len() == seen.len()
        && plan.map.iter().all(|&axis| {
            let Some(slot) = seen.get_mut(axis as usize) else {
                return false;
            };
            if *slot {
                return false;
            }
            *slot = true;
            true
        });
    let product = plan.dims.iter().try_fold(1u64, |n, &dim| {
        (dim != 0).then_some(())?;
        n.checked_mul(dim)
    });
    if !valid_map
        || u64::from(plan.workgroup) != crate::lane::LANE_WORKGROUP
        || product != Some(plan.elements)
        || u32::try_from(plan.elements).is_err()
    {
        return Err(PlanValidationError::PermuteInvalid);
    }
    Ok(())
}

/// Check positive transpose geometry and the carried logical output-element count.
///
/// No tile, barrier, or shared-memory checks apply to this copy/remap recipe. `batched: None` means
/// one rank-2 image; `Some(batch)` must be positive. Dispatch comparison uses saturated products,
/// so success is not proof that the mathematical element count fits u64.
///
/// # Errors
///
/// Returns zero-dimension/workgroup, zero-batch, or dispatch-count errors, in that order.
pub(super) fn validate_transpose_plan(plan: &TransposePlan) -> Result<(), PlanValidationError> {
    if plan.workgroup_x == 0 {
        return Err(PlanValidationError::TransposeZeroWorkgroup {
            workgroup_x: plan.workgroup_x,
        });
    }
    if plan.dispatch_x == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        if let Some(0) = plan.batched {
            return Err(PlanValidationError::TransposeBatchLaw {
                batch: 0,
                m: plan.m,
                n: plan.n,
                dispatch_x: plan.dispatch_x,
            });
        }
        return Ok(());
    }
    if plan.m == 0 || plan.n == 0 {
        return Err(PlanValidationError::TransposeZeroDimension {
            m: plan.m,
            n: plan.n,
        });
    }
    let count = match plan.batched {
        // Batches share one flattened output domain; omitting the factor would leave later matrices
        // undispatched despite a valid per-matrix remap.
        Some(batch) => {
            if batch == 0 {
                return Err(PlanValidationError::TransposeBatchLaw {
                    batch,
                    m: plan.m,
                    n: plan.n,
                    dispatch_x: plan.dispatch_x,
                });
            }
            batch.saturating_mul(plan.m).saturating_mul(plan.n)
        }
        None => plan.m.saturating_mul(plan.n),
    };
    if plan.dispatch_x != count {
        return Err(PlanValidationError::TransposeDispatchMismatch {
            m: plan.m,
            n: plan.n,
            dispatch_x: plan.dispatch_x,
        });
    }
    Ok(())
}

/// Check the axis-sum recipe's operator and reduced-buffer projection floor.
///
/// Construction checks axis range, input/output counts, and the projection against tensor types;
/// only the resolved axis and projection survive in this record. These checks cannot rederive that
/// mapping from an element count.
///
/// # Errors
///
/// Returns an unsupported-operator error unless the operation is sum, or a zero-projection
/// error for zero axis extent or inner stride. The numeric axis itself is not checked here.
pub(super) fn validate_axis_reduction_plan(
    plan: &AxisReductionPlan,
) -> Result<(), PlanValidationError> {
    if !matches!(plan.op, ReduceOp::Sum) {
        return Err(PlanValidationError::not_yet_axis_reduction_op(plan.op));
    }
    if plan.projection.axis_extent == 0 || plan.projection.inner_stride == 0 {
        return Err(PlanValidationError::AxisReductionZeroProjection {
            axis_extent: plan.projection.axis_extent,
            inner_stride: plan.projection.inner_stride,
        });
    }
    Ok(())
}

/// Reject literal zero table/id extents without inventing runtime dimensions.
///
/// Runtime axes are left for launch binding. This does not check token values, table/output shape
/// coherence, or signature resources.
///
/// # Errors
///
/// Returns [`PlanValidationError::GatherZeroDimension`] if a table extent is zero. Empty IDs are valid. In
/// that error only, unavailable runtime extents are reported as zero too.
pub(super) fn validate_gather_plan(plan: &GatherPlan) -> Result<(), PlanValidationError> {
    let table_rows_zero = matches!(plan.table_rows, PlanDim::Literal(0));
    let table_cols_zero = matches!(plan.table_cols, PlanDim::Literal(0));
    if table_rows_zero || table_cols_zero || plan.outer == 0 {
        // The public diagnostic retains its numeric arguments. Runtime axes do not trigger this
        // check; their unavailable value is represented as zero only if another literal zero
        // already caused this error.
        return Err(PlanValidationError::GatherZeroDimension {
            table_rows: plan.table_rows.literal().unwrap_or(0),
            table_cols: plan.table_cols.literal().unwrap_or(0),
            id_count: plan.id_count.literal().unwrap_or(0),
        });
    }
    Ok(())
}

/// Require a positive literal RMS-normalization width.
///
/// The dispatcher skips this helper for runtime plans. Axis, gamma shape/resource, and epsilon
/// facts are checked during construction, not reconstructed here.
///
/// # Errors
///
/// Returns [`PlanValidationError::RmsNormalizationZeroWidth`] for zero width.
pub(super) fn validate_rms_normalization_plan(
    plan: &RmsNormalizationPlan,
) -> Result<(), PlanValidationError> {
    if plan.width == 0 {
        return Err(PlanValidationError::RmsNormalizationZeroWidth { width: plan.width });
    }
    Ok(())
}

/// Require positive rotated/row widths and, in per-row mode, a positive table row count.
///
/// Construction checks even `dim`, `dim <= width`, and the explicit angle-table shape. Those
/// relations, the position, and pairing mode are not validated by this floor check. A
/// launch-bound extent has no static value, so its floor is the call-site launch's check.
///
/// # Errors
///
/// Returns [`PlanValidationError::RopeZeroDimension`] for a literal zero required extent.
/// `rows == 0` is accepted when the representable `per_row` flag is false.
pub(super) fn validate_rope_plan(plan: &RopePlan) -> Result<(), PlanValidationError> {
    if plan.dim.literal() == Some(0)
        || plan.width.literal() == Some(0)
        || (plan.per_row && plan.rows.literal() == Some(0))
    {
        return Err(PlanValidationError::RopeZeroDimension {
            pos: plan.pos,
            dim: plan.dim,
            width: plan.width,
            rows: plan.rows,
        });
    }
    Ok(())
}

/// Require positive literal causal-score row/column extents.
///
/// The dispatcher skips this helper for runtime plans; it does not check the duplicated extent
/// record or inspect masking/softmax arithmetic.
///
/// # Errors
///
/// Returns [`PlanValidationError::CausalMaskedSoftmaxZeroDimension`] for either zero
/// extent.
pub(super) fn validate_causal_masked_softmax_plan(
    plan: &CausalMaskedSoftmaxPlan,
) -> Result<(), PlanValidationError> {
    if plan.rows == 0 || plan.cols == 0 {
        return Err(PlanValidationError::CausalMaskedSoftmaxZeroDimension {
            rows: plan.rows,
            cols: plan.cols,
        });
    }
    Ok(())
}

/// Check packed-matmul extents, tile/workgroup coupling, and the dense-layout exclusion.
///
/// The packed layout is already a closed enum; this does not establish decoder support, block
/// alignment, operand byte counts, or target execution capability.
///
/// # Errors
///
/// Returns zero-dimension, workgroup-mismatch, or F32-fallback errors, in that order. F32
/// must have been routed to the ordinary dense recipe during admission.
pub(super) fn validate_quantized_matmul_plan(
    plan: &QuantizedMatMulPlan,
) -> Result<(), PlanValidationError> {
    if plan.m == 0 || plan.k == 0 || plan.n == 0 || plan.tile == 0 {
        return Err(PlanValidationError::QuantizedMatMulZeroDimension {
            m: plan.m,
            k: plan.k,
            n: plan.n,
            tile: plan.tile,
        });
    }
    if plan.workgroup_x != plan.tile || plan.workgroup_y != plan.tile {
        return Err(PlanValidationError::MatMulWorkgroupMismatch {
            workgroup_x: plan.workgroup_x,
            workgroup_y: plan.workgroup_y,
            tile: plan.tile,
        });
    }
    if plan.layout == radix_mir::abi::PackedStorageLayout::F32 {
        return Err(PlanValidationError::QuantizedMatMulF32Fallback);
    }
    Ok(())
}

/// Check attention's positive axes/strides and optional decode workgroup partition.
///
/// A carried decode output count must be in `1..=64` and divide 64. Sequence-major context
/// additionally requires hidden width equal to the saturated head-count/feature product. Other
/// stride formulas, kind/layout agreement, scale, and the tie between decode geometry and
/// projection kind are construction facts, not established here.
///
/// # Errors
///
/// Returns [`PlanValidationError::BatchedAttentionInvalid`] for any failed predicate.
pub(super) fn validate_batched_attention_plan(
    plan: &super::plan::BatchedAttentionPlan,
) -> Result<(), PlanValidationError> {
    if plan.kv_heads == 0
        || plan.q_per_kv == 0
        || plan.seq == 0
        || plan.head_dim == 0
        || plan.hidden == 0
        || plan.output_strides.contains(&0)
    {
        return Err(PlanValidationError::BatchedAttentionInvalid);
    }
    // Grid derivation divides by this count; it must be nonzero and partition the fixed 64-thread
    // projection workgroup without leftover lanes.
    if plan
        .decode_outputs_per_workgroup
        .is_some_and(|outputs| outputs == 0 || outputs > 64 || 64 % outputs != 0)
    {
        return Err(PlanValidationError::BatchedAttentionInvalid);
    }
    if plan.kind == super::plan::BatchedAttentionKind::ContextSequenceMajor
        && plan.hidden
            != plan
                .kv_heads
                .saturating_mul(plan.q_per_kv)
                .saturating_mul(plan.head_dim)
    {
        return Err(PlanValidationError::BatchedAttentionInvalid);
    }
    Ok(())
}

/// Check positive expert-group contraction extents and square tile/workgroup coupling.
///
/// Unlike the quantized-matmul helper, this does not exclude F32. Packed block alignment, operand
/// storage, and the number or identity of expert resources are not checked here.
///
/// # Errors
///
/// Returns zero-dimension or workgroup-mismatch errors; no plan data is modified.
pub(super) fn validate_grouped_matmul_plan(
    plan: &GroupedMatMulPlan,
) -> Result<(), PlanValidationError> {
    if plan.m == 0 || plan.k == 0 || plan.n == 0 || plan.groups == 0 || plan.tile == 0 {
        return Err(PlanValidationError::GroupedMatMulZeroDimension {
            m: plan.m,
            k: plan.k,
            n: plan.n,
            groups: plan.groups,
            tile: plan.tile,
        });
    }
    if plan.workgroup_x != plan.tile || plan.workgroup_y != plan.tile {
        return Err(PlanValidationError::MatMulWorkgroupMismatch {
            workgroup_x: plan.workgroup_x,
            workgroup_y: plan.workgroup_y,
            tile: plan.tile,
        });
    }
    Ok(())
}

/// Require positive convolution sequence length, channels, and kernel width.
///
/// # Errors
///
/// Returns [`PlanValidationError::SsmConv1dZeroDimension`] for a zero extent. Layout
/// support, state/resources, and convolution arithmetic are outside this check.
pub(super) fn validate_ssm_conv1d_plan(plan: &SsmConv1dPlan) -> Result<(), PlanValidationError> {
    if plan.length == 0 || plan.channels == 0 || plan.kernel_width == 0 {
        return Err(PlanValidationError::SsmConv1dZeroDimension {
            length: plan.length,
            channels: plan.channels,
            kernel_width: plan.kernel_width,
        });
    }
    Ok(())
}

/// Require positive state-space recurrence length and state width.
///
/// # Errors
///
/// Returns [`PlanValidationError::SsmScanZeroDimension`] for a zero extent. This is not
/// the general prefix-scan validator and does not inspect recurrence state or layout support.
pub(super) fn validate_ssm_scan_plan(plan: &SsmScanPlan) -> Result<(), PlanValidationError> {
    if plan.length == 0 || plan.state_dim == 0 {
        return Err(PlanValidationError::SsmScanZeroDimension {
            length: plan.length,
            state_dim: plan.state_dim,
        });
    }
    Ok(())
}

/// Enforce tile-local addressing geometry, with a nonbatched one-row exception.
///
/// A cooperative tile needs both lane axes equal to its edge. A one-row independent-column body has
/// no y tile, so it may use `(w, 1)` where w is a tile multiple at most 64. Batch count one keeps
/// this exception separate from the cooperative batched body. The predicate does not independently
/// reject zero x lanes in that exception; callers still need valid launch geometry. A zero tile is
/// rejected before any multiple test. Since the exception uses the separate `m` field, runtime
/// construction's zero placeholder cannot establish a one-row specialization.
fn validate_matmul_workgroup(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    if plan.tile == 0 {
        return Err(PlanValidationError::MatMulZeroDimension {
            m: plan.m,
            k: plan.k,
            n: plan.n,
            tile: plan.tile,
        });
    }
    if plan.workgroup_x != plan.tile || plan.workgroup_y != plan.tile {
        // Independent output columns do not share y-addressed tiles. Limit this exception to one
        // nonbatched row; batched plans keep cooperative tiling.
        let one_row = plan.batch == 1
            && plan.m == 1
            && plan.workgroup_y == 1
            && plan.workgroup_x.is_multiple_of(plan.tile)
            && plan.workgroup_x <= 64;
        if !one_row {
            return Err(PlanValidationError::MatMulWorkgroupMismatch {
                workgroup_x: plan.workgroup_x,
                workgroup_y: plan.workgroup_y,
                tile: plan.tile,
            });
        }
    }
    Ok(())
}

/// Require two complete operand tiles and bound each buffer's bytes independently.
///
/// Cooperative loads address every `tile * tile` slot, so a smaller buffer is not a harmless memory
/// optimization. Width/name coherence and the combined two-buffer footprint are not checked; the
/// canonical constructor supplies four-byte slots and distinct logical names.
fn validate_matmul_shared_memory(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    let expected_slots = u64::from(plan.tile) * u64::from(plan.tile);
    for layout in [&plan.shared_memory.shared_a, &plan.shared_memory.shared_b] {
        if u64::from(layout.slot_count) != expected_slots {
            return Err(PlanValidationError::MatMulSharedMemoryLayout {
                buffer_name: layout.buffer_name.clone(),
                slot_count: u64::from(layout.slot_count),
                expected_slots,
            });
        }
        validate_shared_memory_sizing(layout)?;
    }
    Ok(())
}

/// Check the matmul schedule starts with a load barrier and contains a reuse barrier.
///
/// The load barrier publishes tiles to the inner product; the inner-product barrier prevents
/// premature overwrite by the next K iteration. Reduction-step phases are rejected. Extra
/// load/inner-product phases are accepted, and this phase-count test does not analyze actual
/// control flow, divergent guards, or exact read/write placement.
fn validate_matmul_barrier_coverage(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    let load = BarrierPoint {
        after: BarrierPhase::SharedMemoryLoad,
    };
    let step = BarrierPoint {
        after: BarrierPhase::InnerProductStep,
    };
    let cross_recipe_barriers = plan
        .barriers
        .iter()
        .filter(|point| matches!(point.after, BarrierPhase::ReductionStep))
        .count();
    if cross_recipe_barriers > 0 {
        // A tree-step barrier cannot satisfy the distinct tile-reuse phase; mixing schedules would
        // hide a malformed recipe rather than repair it.
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::ReductionStep,
            required_count: 0,
            present_count: u32::try_from(cross_recipe_barriers).unwrap_or(u32::MAX),
        });
    }
    let load_count = plan.barriers.iter().filter(|point| **point == load).count();
    let step_count = plan.barriers.iter().filter(|point| **point == step).count();
    if plan.barriers.first() != Some(&load) {
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::SharedMemoryLoad,
            required_count: 1,
            present_count: u32::try_from(load_count).unwrap_or(u32::MAX),
        });
    }
    if step_count == 0 {
        return Err(PlanValidationError::BarrierDominance {
            phase: BarrierPhase::InnerProductStep,
            required_count: 1,
            present_count: u32::try_from(step_count).unwrap_or(u32::MAX),
        });
    }
    Ok(())
}

/// Reject zero literal M/K/N or tile, but leave runtime extent checks to launch binding.
///
/// The earlier workgroup check already rejects zero tile even on runtime plans. Here `dims` is
/// consulted only to distinguish runtime from literal; literal values inside `dims` are not
/// compared with the separate `m/k/n` fields.
fn validate_matmul_zero_dimension(plan: &MatMulPlan) -> Result<(), PlanValidationError> {
    // Zero placeholders are not runtime dimensions. Checking them here would reject every runtime
    // plan before the call-site shape can be bound.
    if matches!(plan.dims, super::MatMulDims::Runtime { .. }) {
        return Ok(());
    }
    if plan.tile == 0 || plan.m == 0 || plan.k == 0 || plan.n == 0 {
        return Err(PlanValidationError::MatMulZeroDimension {
            m: plan.m,
            k: plan.k,
            n: plan.n,
            tile: plan.tile,
        });
    }
    Ok(())
}

/// First failed predicate in static kernel-plan validation.
///
/// Variants preserve offending counts and logical buffer identities without a source span or target
/// diagnostic code. Several capacity variants are produced directly by
/// `CollectionKernelPlan::validate` in `build.rs`. These are recipe-data refusals, separate from
/// `MirValidationError` and launch-time geometry errors; callers must not mistake them for proof
/// that arbitrary MIR or a target is invalid. Display text is human-readable, not a stable message
/// format. Match the variants and their fields instead of parsing that text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanValidationError {
    /// A shared-input GEMV has invalid extents or overlapping input/output bindings.
    SharedInputGemvInvalid,
    /// Minimum required barrier phase coverage is missing, the first phase is wrong, or a phase
    /// belongs to another recipe. This reports schedule data, not a demonstrated MIR CFG violation.
    BarrierDominance {
        /// Phase whose required or forbidden occurrence caused failure.
        phase: BarrierPhase,
        /// Minimum required occurrences, or zero for a forbidden cross-recipe phase.
        required_count: u32,
        /// Observed occurrences of that phase; a wrong first phase can fail even at this count.
        present_count: u32,
    },
    /// A tree/grid/scan workgroup width is zero or not a power of two. `workgroup_x` is the
    /// offending lane count, not an element extent.
    NonPowerOfTwoWorkgroup { workgroup_x: u32 },
    /// A lane-grid group launch carries an axis count outside the nonempty source prefix.
    LaneGridGroupAxesInvalid {
        /// Carried group axis count.
        group_outer_axes: u8,
        /// Carried source tensor axis count.
        rank: u8,
    },
    /// A lane-grid plan combines an authored group launch with a nested cooperative site.
    LaneGridGroupWithNestedWorkgroup,
    /// Reduction partial-slot count disagrees with the canonical number of workgroups. It does
    /// not identify conflicting store instructions; store exclusivity follows the recipe law.
    OutputWriteExclusivity {
        /// Carried output partial-record count.
        output_slots: u64,
        /// Expected `ceil(length / workgroup_x)` records.
        expected_partials: u64,
    },
    /// One shared buffer exceeds the conservative per-buffer byte ceiling.
    SharedMemorySizing {
        /// Logical recipe buffer identity, not a target variable or physical allocation.
        buffer_name: String,
        /// Computed footprint in bytes, saturated on overflow.
        bytes: u64,
        /// Static ceiling in bytes used for this comparison.
        limit: u64,
    },
    /// The reduction domain is empty or its partial count does not tile the source.
    OobPaddingCoverage {
        /// True source element count.
        length: u64,
        /// Carried workgroup lane width.
        workgroup_x: u32,
        /// Reported end of grid coverage, saturated; zero for an empty/invalid domain.
        covered_until: u64,
    },
    /// Workgroup axes violate the tile relation and any applicable dense one-row exception.
    MatMulWorkgroupMismatch {
        /// Observed x-axis lane count.
        workgroup_x: u32,
        /// Observed y-axis lane count.
        workgroup_y: u32,
        /// Required square tile edge in elements/lanes.
        tile: u32,
    },
    /// A dense operand tile has a slot count different from `tile * tile`.
    MatMulSharedMemoryLayout {
        /// Logical left/right tile buffer identity.
        buffer_name: String,
        /// Observed element slots, not bytes.
        slot_count: u64,
        /// Required squared tile edge in element slots.
        expected_slots: u64,
    },
    /// Dense literal matmul has a zero extent or any dense plan has a zero tile. `m`, `k`, and `n`
    /// are carried element extents; `tile` is the square tile edge.
    MatMulZeroDimension { m: u64, k: u64, n: u64, tile: u32 },
    /// Batch counts are zero or right-to-left sharing is not an exact division. `batch` counts left
    /// batches; `right_batch` counts right batches shared across them.
    MatMulBatchLaw { batch: u64, right_batch: u64 },
    /// Explicit softmax rows/width or mask divisibility fail the batch floor.
    RowSoftmaxBatchLaw {
        /// Flattened independent row count.
        batch: u64,
        /// Elements in each row.
        width: u64,
        /// Carried mask element count; zero also reports an absent mask on a row/width failure.
        mask_count: u64,
    },
    /// Invalid axis map, extent product, index domain, or workgroup for a permutation.
    PermuteInvalid,
    /// Log-sum-exp axis, extents, or strided launch geometry are inconsistent.
    LogSumExpInvalid,
    /// Transpose source extents must be positive. `m` is the source row count and `n` the source
    /// column count.
    TransposeZeroDimension { m: u64, n: u64 },
    /// Transpose x-axis lane width is zero. `workgroup_x` is the invalid lane count.
    TransposeZeroWorkgroup { workgroup_x: u32 },
    /// Transpose dispatch differs from the saturated expected total, including any batch factor.
    /// `m` and `n` are per-matrix source extents; `dispatch_x` is the carried logical output count.
    /// The batch factor is not included in this error payload.
    TransposeDispatchMismatch { m: u64, n: u64, dispatch_x: u64 },
    /// A carried transpose batch count is zero.
    TransposeBatchLaw {
        /// Observed leading-axis batch count.
        batch: u64,
        /// Source rows per matrix.
        m: u64,
        /// Source columns per matrix.
        n: u64,
        /// Carried logical output-element extent across batches.
        dispatch_x: u64,
    },
    /// Axis reduction currently admits sum only. `op` is the unsupported carried combination
    /// operator.
    AxisReductionUnsupportedOp { op: ReduceOp },
    /// The reduced-buffer projection has a zero component. `axis_extent` counts reduced source
    /// positions; `inner_stride` is the following-axis product.
    AxisReductionZeroProjection { axis_extent: u64, inner_stride: u64 },
    /// At least one row-gather extent is a literal zero.
    GatherZeroDimension {
        /// Table rows; zero may also stand for an unavailable runtime extent in this error.
        table_rows: u64,
        /// Table row width; zero may also stand for an unavailable runtime extent.
        table_cols: u64,
        /// Selected row count; zero may also stand for an unavailable runtime extent.
        id_count: u64,
    },
    /// A retained scatter-add fact violates its shape or element-carrier laws.
    ScatterAddInvalid,
    /// Indexed axis, operand shapes or carriers disagree.
    IndexedInvalid,
    /// Literal normalization width is zero. `width` is the invalid row/gamma extent.
    RmsNormalizationZeroWidth { width: u64 },
    /// A required rotation extent is zero; per-row mode also requires positive rows.
    RopeZeroDimension {
        /// Carried position for context; a zero position is not itself invalid.
        pos: PlanDim,
        /// Number of row elements to rotate.
        dim: PlanDim,
        /// Full row element extent.
        width: PlanDim,
        /// Per-row table count; zero is only refused in per-row mode.
        rows: PlanDim,
    },
    /// Literal causal score rows or columns are zero. `rows` counts query positions and `cols`
    /// counts key positions.
    CausalMaskedSoftmaxZeroDimension { rows: u64, cols: u64 },
    /// Packed contraction has a zero M/K/N extent or tile. `m`, `k`, and `n` count elements on
    /// contraction axes; `tile` is the square edge.
    QuantizedMatMulZeroDimension { m: u64, k: u64, n: u64, tile: u32 },
    /// An F32 weight layout incorrectly remained in the quantized recipe instead of dense matmul.
    QuantizedMatMulF32Fallback,
    /// Expert-group contraction has a zero axis, group count, or tile.
    GroupedMatMulZeroDimension {
        /// Activation rows per contraction.
        m: u64,
        /// Contracted feature extent.
        k: u64,
        /// Output feature extent.
        n: u64,
        /// Leading expert-slice count.
        groups: u64,
        /// Square tile edge.
        tile: u32,
    },
    /// Attention has a zero axis/stride, an invalid decode partition, or incoherent context width.
    /// This variant carries no per-predicate payload; it does not imply every stride was rederived.
    BatchedAttentionInvalid,
    /// State-space convolution has a zero required extent.
    SsmConv1dZeroDimension {
        /// Sequence element count.
        length: u64,
        /// Channel extent.
        channels: u64,
        /// Convolution tap count.
        kernel_width: u64,
    },
    /// State-space recurrence has a zero required extent. `length` counts sequence positions;
    /// `state_dim` is the state width.
    SsmScanZeroDimension { length: u64, state_dim: u64 },
    /// Declared sum lane width differs from its portable tree workgroup. `lane_width` is the
    /// declaration count; `workgroup_x` is the tree-floor lane count.
    DistributedSumLaneWidthMismatch { lane_width: u32, workgroup_x: u32 },
    /// Declared sum source length is zero. The current validator calls the tree floor first, which
    /// already rejects this case.
    DistributedSumZeroLength,
    /// A grid reduction retains no source-workgroup partial rows.
    GridReduceZeroPartialsCap,
    /// A grouped grid reduction has no bucket axes; use `None` for the scalar form.
    GridReduceEmptyGroupShape,
    /// The checked product of a grid reduction's literal bucket extents exceeds u64.
    GridReduceGroupCountOverflow,
    /// The checked workgroup-row by bucket partial-record count exceeds u64.
    GridReducePartialSlotsOverflow,
    /// A prefix scan retains no source-block summary rows.
    ScanZeroBlocksCap,
    /// A prefix scan declares an empty finite group domain.
    ScanZeroGroupCount,
    /// A prefix scan assigns zero bytes to each output prefix value.
    ScanZeroElementBytes,
    /// A scan summary-record count exceeds u32 or its total summary-byte count exceeds u64.
    /// The record-width accessor itself uses unchecked u32 arithmetic; this variant does not
    /// catch overflow inside that accessor.
    ScanPartialSlotsOverflow,
}

impl PlanValidationError {
    /// A valid axis reduction whose combination operator this plan has not implemented yet.
    pub(super) fn not_yet_axis_reduction_op(op: ReduceOp) -> Self {
        Self::AxisReductionUnsupportedOp { op }
    }
}

impl fmt::Display for PlanValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Keep formatting separate from refusal policy: callers can preserve the typed predicate
        // and numeric facts without depending on this human-readable wording.
        match self {
            Self::SharedInputGemvInvalid => {
                write!(f, "invalid shared-input GEMV extents or bindings")
            }
            Self::BarrierDominance {
                phase,
                required_count,
                present_count,
            } => write!(
                f,
                "barrier dominance: {phase:?} barrier required {required_count} time(s), plan has {present_count}"
            ),
            Self::NonPowerOfTwoWorkgroup { workgroup_x } => write!(
                f,
                "tree reduction requires a power-of-two workgroup size, got {workgroup_x}"
            ),
            Self::LaneGridGroupAxesInvalid {
                group_outer_axes,
                rank,
            } => write!(
                f,
                "a lane-grid group launch must own the full source rank {rank}, got \
                 {group_outer_axes} group axis count(s)"
            ),
            Self::LaneGridGroupWithNestedWorkgroup => write!(
                f,
                "a lane-grid plan cannot combine a group launch with a nested workgroup site"
            ),
            Self::OutputWriteExclusivity {
                output_slots,
                expected_partials,
            } => write!(
                f,
                "output-write exclusivity: {output_slots} partial slot(s) does not tile the tensor (expected {expected_partials})"
            ),
            Self::SharedMemorySizing {
                buffer_name,
                bytes,
                limit,
            } => write!(
                f,
                "shared-memory sizing: {buffer_name} is {bytes} bytes, exceeding the {limit}-byte workgroup-memory limit"
            ),
            Self::OobPaddingCoverage {
                length,
                workgroup_x,
                covered_until,
            } => write!(
                f,
                "OOB padding coverage: tensor length {length} with workgroup_x {workgroup_x} is not covered up to {covered_until}"
            ),
            Self::MatMulWorkgroupMismatch {
                workgroup_x,
                workgroup_y,
                tile,
            } => write!(
                f,
                "matmul workgroup ({workgroup_x}, {workgroup_y}) must equal the {tile}×{tile} tile grid (PRP-004 U2)"
            ),
            Self::MatMulSharedMemoryLayout {
                buffer_name,
                slot_count,
                expected_slots,
            } => write!(
                f,
                "matmul shared memory {buffer_name} has {slot_count} slots, expected {expected_slots} (tile × tile)"
            ),
            Self::MatMulZeroDimension { m, k, n, tile } => write!(
                f,
                "matmul requires positive M/K/N and a non-zero tile, got M={m}, K={k}, N={n}, tile={tile}"
            ),
            Self::MatMulBatchLaw { batch, right_batch } => write!(
                f,
                "matmul batch law violated: batch={batch}, right_batch={right_batch} (both must be positive and right_batch must divide batch)"
            ),
            Self::RowSoftmaxBatchLaw {
                batch,
                width,
                mask_count,
            } => write!(
                f,
                "row-softmax batch law violated: batch={batch}, width={width}, mask_count={mask_count} (batch and width must be positive; a carried mask count must be positive and divide batch·width)"
            ),
            Self::LogSumExpInvalid => write!(f, "invalid logsumexp dimensions or axis"),
            Self::PermuteInvalid => write!(f, "invalid permutation map, dimensions, or workgroup"),
            Self::TransposeZeroDimension { m, n } => write!(
                f,
                "transpose requires positive source dims, got M={m}, N={n}"
            ),
            Self::TransposeZeroWorkgroup { workgroup_x } => write!(
                f,
                "transpose requires a positive workgroup lane count, got {workgroup_x}"
            ),
            Self::TransposeDispatchMismatch { m, n, dispatch_x } => write!(
                f,
                "transpose dispatch extent {dispatch_x} must tile exactly {m}×{n} = {} output elements",
                m.saturating_mul(*n)
            ),
            Self::TransposeBatchLaw {
                batch,
                m,
                n,
                dispatch_x,
            } => write!(
                f,
                "batched transpose batch law violated: batch={batch}, m={m}, n={n}, dispatch_x={dispatch_x} (batch must be positive and dispatch_x must equal batch·M·N)"
            ),
            Self::AxisReductionUnsupportedOp { op } => {
                write!(f, "axis-reduction recipe v1 admits only Sum, got {op:?}")
            }
            Self::AxisReductionZeroProjection {
                axis_extent,
                inner_stride,
            } => write!(
                f,
                "axis-reduction reduced-resource projection must be positive, got axis extent {axis_extent}, inner stride {inner_stride}"
            ),
            Self::GatherZeroDimension {
                table_rows,
                table_cols,
                id_count,
            } => write!(
                f,
                "row-gather requires positive dims, got table {table_rows}×{table_cols}, id count {id_count}"
            ),
            Self::RmsNormalizationZeroWidth { width } => write!(
                f,
                "RMS-normalization requires a positive normalization width, got {width}"
            ),
            Self::RopeZeroDimension {
                pos,
                dim,
                width,
                rows,
            } => write!(
                f,
                "RoPE requires a positive rotated width, row width, and per-row count, got pos={pos:?}, dim={dim:?}, width={width:?}, rows={rows:?}"
            ),
            Self::CausalMaskedSoftmaxZeroDimension { rows, cols } => write!(
                f,
                "causal masked-softmax requires positive row/column extents, got rows={rows}, cols={cols}"
            ),
            Self::QuantizedMatMulZeroDimension { m, k, n, tile } => write!(
                f,
                "quantized matmul requires positive M/K/N and a non-zero tile, got M={m}, K={k}, N={n}, tile={tile}"
            ),
            Self::QuantizedMatMulF32Fallback => write!(
                f,
                "quantized matmul F32 layout must fall back to TiledMatMul"
            ),
            Self::GroupedMatMulZeroDimension {
                m,
                k,
                n,
                groups,
                tile,
            } => write!(
                f,
                "grouped matmul requires positive M/K/N/groups and a non-zero tile, got M={m}, K={k}, N={n}, groups={groups}, tile={tile}"
            ),
            Self::BatchedAttentionInvalid => write!(
                f,
                "batched attention requires positive axes, coherent strides, and a sequence-major context width"
            ),
            Self::IndexedInvalid => write!(f, "invalid indexed gather or scatter plan"),
            Self::ScatterAddInvalid => write!(
                f,
                "scatter-add requires paired extents, a positive result shape, unsigned u32 ids, and a supported floating-point update carrier"
            ),
            Self::SsmConv1dZeroDimension {
                length,
                channels,
                kernel_width,
            } => write!(
                f,
                "ssm conv1d requires positive length, channels, and kernel width, got length={length}, channels={channels}, kernel_width={kernel_width}"
            ),
            Self::SsmScanZeroDimension { length, state_dim } => write!(
                f,
                "ssm scan requires positive length and state dim, got length={length}, state_dim={state_dim}"
            ),
            Self::DistributedSumLaneWidthMismatch {
                lane_width,
                workgroup_x,
            } => write!(
                f,
                "distributed sum lane width {lane_width} must equal the tree-floor workgroup lane count {workgroup_x}"
            ),
            Self::DistributedSumZeroLength => {
                write!(f, "distributed sum requires a positive source length")
            }
            Self::GridReduceZeroPartialsCap => {
                write!(f, "grid reduction requires at least one partial slot")
            }
            Self::GridReduceEmptyGroupShape => {
                write!(
                    f,
                    "grouped grid reduction shape must have at least one axis"
                )
            }
            Self::GridReduceGroupCountOverflow => {
                write!(f, "grouped grid reduction bucket count overflows u64")
            }
            Self::GridReducePartialSlotsOverflow => {
                write!(f, "grouped grid reduction partial slot count overflows u64")
            }
            Self::ScanZeroBlocksCap => write!(f, "scan requires at least one source block"),
            Self::ScanZeroGroupCount => write!(f, "scan requires at least one group"),
            Self::ScanZeroElementBytes => {
                write!(f, "scan prefix values require a positive byte width")
            }
            Self::ScanPartialSlotsOverflow => write!(f, "scan summary allocation overflows u64"),
        }
    }
}

impl std::error::Error for PlanValidationError {}
