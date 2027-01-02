//! Tensor-expression kernels: the bodies the planner calls `Elementwise`,
//! `Transpose` and `TreeReduction`.
//!
//! These kernels have no `thread lane` loop. Their body is a straight-line MIR
//! block of whole-tensor operations (`tensor_add`, `tensor_fill`, a tensor
//! `gelu`, ...), or plain scalar arithmetic over by-value parameters. The
//! lowering reads the block as one element of the result would: every tensor
//! value is the value of its element at the lane's position, so a tensor
//! operation is the same operation on scalars, and a whole kernel is a lane
//! program over the result's elements.
//!
//! # What it takes
//!
//! * **Elementwise:** one block of `tensor_add`, `tensor_sub`, `tensor_mul`,
//!   `tensor_div`, `tensor_neg`, `tensor_fill`, `tensor_relu`, `tensor_gelu`,
//!   tensor `exp`, `sqrt`, `sin`, `cos`, `tanh`, the tensor lifts of `+ - * / ÷`
//!   and negation, the comparison lifts (`≺ ≻ ≼ ≽ ≈ ≉`, each a flag per
//!   element), the boolean lifts (`∧ ∨ ∼`), the select (`c ✓ a ✗ b`, a scalar
//!   branch broadcast), scalar arithmetic and copies, the runtime conversions
//!   of the lane body between numbers, the integer bitwise and shift
//!   operators, constants, by-value scalar and
//!   vector parameters, lane projections and constant-index tensor reads,
//!   tuples (several results) and vectors built from scalars. Elements are
//!   `f32` (or `f64` where the target has it) and plain integers; an
//!   integer cell traps at the store, as for a lane kernel, a policy-float
//!   cell stores through its width's scalar (only a `trapping` cell faults,
//!   on a non-finite value, and a read of one is known finite), and the
//!   arithmetic
//!   of a modular (`wrapping`) word is its ring, reduced at 64 bits. The launch
//!   is one lane per group of four result elements (all results the same size),
//!   or a single lane when the results hold one element; a body that stores the
//!   one element itself stores it there, and the result store does not repeat
//!   it. A group of a literal count divisible by four reads its tensors with one
//!   four-wide load where the group base proves 16-byte alignment; any other
//!   count keeps per-element loads and guards its scalar remainder. An operand
//!   with fewer elements than the result is read at `index % count` (a rank-one bias), and a
//!   one-element operand at zero.
//! * **Transpose:** `[m, n]` to `[n, m]`, or the batched `[b, m, n]` to
//!   `[b, n, m]`. Eligible f32, f64, i32 and u32 transposes use a padded 32×32 shared tile
//!   in a literal 32×8 workgroup, one workgroup per tile of a
//!   `[tile columns, tile rows, batch heads]` grid; other types and targets use one lane
//!   per result element. A supported
//!   pointwise tail is evaluated at each owned transposed cell: on the shared
//!   tile's value after its barrier where the tile is eligible, and at the
//!   scalar launch's transposed lane position otherwise. This fused tail is the
//!   direct-lowering form; a body with a computed prefix is staged by
//!   `kernel_decomposition` instead, which keeps each transpose bare.
//! * **TreeReduction:** the plan's grid of workgroups, each folding its slice
//!   of the source into one partial: a grid-stride accumulation per lane, then
//!   the halving tree over the lanes, the order the plan declares. A `Mean`
//!   partial is divided by the true length; the host combines the partials.
//!   The source is a tensor parameter, or the operand of the plan's call when
//!   a body of elementwise statements computes it: a lane stage ahead of the
//!   fold evaluates those statements as one element would and writes the
//!   operand to a scratch, which the fold then reads. A body of scalar
//!   statements after the reduction is a tail: the fold stores every partial
//!   to a scratch, one cell per workgroup, and a one-lane stage folds the
//!   cells in the host combine's ascending order, lowers the tail over that
//!   value, and stores it to the output cell the dispatcher returns as the
//!   result. A tail admits a literal Sum or Mean plan of at most 256
//!   partials; a run-time shaped plan, a Max or Min multi-partial plan, and
//!   a plan over the bound are refused by name.
//! * **AxisReduction:** a body of tensor operations around one `sum_axis`: see
//!   [`axis`].
//!
//! A flag per element is an intermediate of the lane (a `bool` carrier): the
//! mask of a select, or an operand of the boolean lifts.
//!
//! It refuses by name what it does not take: a run-time shaped tensor that is
//! not a transpose, a whole-tensor tree reduction, or a same-shape /
//! trailing-suffix elementwise expression over parameters, `d64`,
//! raw bits, policy words, integer division, reindexing, a run-time shaped
//! reduction whose computed operand has no matching parameter shape, a
//! run-time shaped, Max or Min, or over-256-partial tree reduction tail, the
//! coalescing lift (no element
//! of a device tensor is `nihil`, so there is no element to replace), and any statement it has no
//! reading of.

use super::body::{RecordFieldKind, RecordParam, convert, convert_with, policy_of, record_tensor};
use super::types::{
    Carrier, Cell, carrier, cell, impossible, internal, modular_width, native_fma_carrier,
    non_native_width, not_yet, resolve, tensor_element, vector_shape,
};
use super::{LANE_WORKGROUP, LaneKernel, lane_workgroup_for_target, param_name};
use crate::LowerError;
use crate::kernel_plan::{CollectionKernelPlan, ReduceOp};
use radix_kir::build::expr;
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{
    ArithOp, CompareOp, Constant, MathFn, Rounding, StorePolicy, StorePolicyKind, UnaryOp,
};
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::program::KernelDomain;
use radix_kir::range::Facts;
use radix_kir::types::{AccessWidth, ElemType, Type as KirType};
use radix_kir::{
    Determinism, Expr, Feature, Kernel, KernelTier, Launch, Place, Program, ScalarType,
    ScratchInit, Size, SpanReason, StageSpan, Stmt, Target, VarId,
};
use radix_lexer::Symbol;
use radix_mir::{
    MirBinOp, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirIntrinsic,
    MirKernelResourceAccess, MirKernelResourceKind, MirLiftOp, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirUnOp,
    MirValue, MirValueId, MirValueKind,
    abi::RUNTIME_SHAPED_ELEMENT_COUNT,
    device_copy_into::{pointwise_class_copy, projected_copy_operands},
    kernel_shift_view::{ShiftViewEdge, WholeTensorShiftView},
};
use radix_types::{IndexExpr, MirBinaryMathFunction, MirMathFunction, Type};
use std::collections::{BTreeMap, HashMap};

mod axis;
mod state;

use state::{
    LiveProjection, ReductionProgress, TensorState, copy_origin, read_live_operand,
    read_window_root, reduction_runtime, transaction, transpose_elements,
};

#[cfg(test)]
#[path = "tensor_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tensor_coalesce_cache_test.rs"]
mod coalesce_cache_tests;

#[cfg(test)]
#[path = "tensor_proof_test.rs"]
mod proof_tests;

#[cfg(test)]
#[path = "tensor_compare_test.rs"]
mod compare_tests;

/// The elementwise group: four consecutive result elements per lane.
const GROUP: u32 = 4;

/// The lanes of the workgroup a tree reduction folds with, at least: the fold's
/// partial count must reach the target's subgroup width, and a halving tree
/// over more partials than a plan's own lanes adds only exact identities.
const FOLD_LANES: u32 = 128;

/// The most partials a tail stage unrolls into its ascending chain: a literal
/// Sum or Mean plan at or under the bound admits, a plan over it refuses by
/// name.
const REDUCTION_TAIL_PARTIALS_MAX: u64 = 256;

/// The scratch a tree reduction's prologue stage writes its computed operand to.
const REDUCTION_OPERAND: &str = "reduction_operand";

/// The scratch a tree reduction's fold stores its partials to when a tail
/// stage reads them, one cell per workgroup: the tail folds the cells in the
/// host combine's ascending order, so a tail over the scratch is the tail
/// over the host-combined result.
const REDUCTION_TOTAL: &str = "reduction_total";

/// Build the host's left-to-right sum, without adding a zero identity. The
/// caller must bound the partial count before emitting this unrolled chain.
fn reduction_tail_partials(partials: u64, mut bind: impl FnMut(Expr) -> Expr) -> Expr {
    assert!(partials > 0);
    let mut total = bind(expr::load(expr::scratch_at(
        REDUCTION_TOTAL,
        expr::lit_u64(0),
    )));
    for index in 1..partials {
        let next = bind(expr::load(expr::scratch_at(
            REDUCTION_TOTAL,
            expr::lit_u64(index),
        )));
        total = bind(expr::add(total, next));
    }
    total
}

/// The padded 32×33 f32 shared tile that a transposing lane loads rows into and
/// stores columns out of: 32 rows, plus one pad column so that a column read
/// does not fall on the same bank at every step.
const TRANSPOSE_TILE: &str = "transpose_tile";

/// The side of the tiled transpose's square tile.
const TRANSPOSE_TILE_SIDE: u64 = 32;

/// The tile rows one lane of the 32×8 tiled workgroup owns.
const TRANSPOSE_TILE_ROWS: u64 = 8;

/// The launch of a tiled transpose: a literal 32×8 workgroup per tile, over a
/// `grid` of `[tile columns, tile rows, batch heads]`.
fn transpose_tile_launch(grid: [Size; 3]) -> Launch {
    Launch {
        workgroup: [
            Size::lit(TRANSPOSE_TILE_SIDE),
            Size::lit(TRANSPOSE_TILE_ROWS),
            Size::lit(1),
        ],
        grid,
    }
}

/// A lane stage a tensor-expression plan puts ahead of its own launch, and the
/// launch it runs with.
#[derive(Debug, Clone)]
struct PendingStage {
    body: Vec<Stmt>,
    launch: Launch,
}

/// Lower a tensor-expression kernel (`plan` is `Elementwise`, `Transpose` or
/// `TreeReduction`) to a KIR program for `target`.
///
/// # Errors
///
/// [`LowerError::Unsupported`] naming the first form the lowering does not take.
pub fn lower_tensor_kernel(
    kernel: &LaneKernel<'_>,
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_tensor_kernel_with_prelaunch(kernel, None, plan, target, tier, determinism)
}

/// As [`lower_tensor_kernel`], additionally seeding KIR range facts from the
/// kernel's extracted host prelaunch check.
pub fn lower_tensor_kernel_with_prelaunch(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    lower_tensor_kernel_with_provenance(kernel, prelaunch, plan, target, tier, determinism)
        .map(|lowered| lowered.program)
}

/// A lowered tensor program and the reduction tail that owns its final result.
#[derive(Debug)]
pub struct LoweredTensorKernel {
    /// The stages and their ordered launches.
    pub program: Program,
    /// Number of partials consumed by the final tail, if one was emitted.
    pub reduction_tail_partials: Option<u64>,
}

/// Lower a tensor kernel and report whether its final result is written by a tail.
///
/// # Errors
///
/// Returns the same named lowering refusals as [`lower_tensor_kernel_with_prelaunch`].
pub fn lower_tensor_kernel_with_provenance(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<LoweredTensorKernel, LowerError> {
    let mut reduction_tail_partials = None;
    let program = lower_tensor_kernel_impl(
        kernel,
        prelaunch,
        plan,
        target,
        tier,
        determinism,
        &mut reduction_tail_partials,
        false,
    )?;
    Ok(LoweredTensorKernel {
        program,
        reduction_tail_partials,
    })
}

/// Lower an elementwise tensor kernel for partitioned execution when its writes
/// can be proven lane-local. Other forms keep their ordinary fallback.
pub fn lower_spanned_tensor_kernel_with_provenance(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<LoweredTensorKernel, LowerError> {
    let mut reduction_tail_partials = None;
    let program = lower_tensor_kernel_impl(
        kernel,
        prelaunch,
        plan,
        target,
        tier,
        determinism,
        &mut reduction_tail_partials,
        true,
    )?;
    Ok(LoweredTensorKernel {
        program,
        reduction_tail_partials,
    })
}

fn lower_tensor_kernel_impl(
    kernel: &LaneKernel<'_>,
    prelaunch: Option<&radix_mir::MirFunction>,
    plan: &CollectionKernelPlan,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    reduction_tail_partials: &mut Option<u64>,
    spanned: bool,
) -> Result<Program, LowerError> {
    // Tensor plans can contain several parallel or cooperative stages. Until
    // their publication is transactional, refuse recoverable external writes.
    super::refuse_recoverable_cooperative_gpu(kernel, target)?;
    let mut lowering = Lowering::new(kernel, target, plan)?;
    lowering.spanned = spanned
        && matches!(plan, CollectionKernelPlan::Elementwise)
        && !lowering.shift_views.is_empty()
        && lowering.projection.outs.len() == 1
        && lowering.class_copy.is_none();
    if let CollectionKernelPlan::AxisReduction(plan) = plan {
        return lowering.axis_reduction(plan, target, tier, determinism);
    }
    // Unequal literal results are independent lane domains. Lower each result's
    // dependency slice separately, so a smaller result never evaluates reads at
    // the larger result's lane position.
    if matches!(plan, CollectionKernelPlan::Elementwise)
        && lowering
            .projection
            .outs
            .iter()
            .any(|out| out.count != lowering.projection.outs[0].count)
    {
        if lowering.projection.outs.iter().any(|out| {
            out.count == RUNTIME_SHAPED_ELEMENT_COUNT || out.local.is_none() || out.parameter
        }) {
            return Err(not_yet("results of different element counts"));
        }
        let outs = lowering.projection.outs.clone();
        let assumptions = super::assumptions::extract_tensor_assumptions(
            kernel,
            &lowering.projection.params,
            prelaunch,
        );
        let mut stages = Vec::new();
        for out in outs {
            let mut result = lowering.clone();
            result.projection.outs = vec![out.clone()];
            result.result_root = out.local;
            result.spanned = false;
            let (body, launch, _) = result.elementwise()?;
            stages.push((body, launch));
        }
        let assemble = |domain| {
            let mut builder = radix_kir::build::ProgramBuilder::new(kernel.name, target, tier);
            builder.determinism(determinism);
            for (index, (body, launch)) in stages.iter().enumerate() {
                builder.stage(
                    Kernel {
                        signature: lowering.projection.params.clone(),
                        domain,
                        name: format!("{}.result{index}", kernel.name),
                        params: lowering.projection.params.clone(),
                        shared: Vec::new(),
                        private: Vec::new(),
                        body: body.clone(),
                        assumptions: assumptions.clone(),
                    },
                    launch.clone(),
                );
                builder.span(StageSpan::First {
                    reason: SpanReason::Staged,
                });
            }
            builder.build()
        };
        return Ok(proven_lane_or_cooperative(
            target,
            assemble(KernelDomain::Lane),
            || assemble(KernelDomain::Cooperative),
        ));
    }
    let (body, launch, shared_fold) = match plan {
        CollectionKernelPlan::Elementwise => lowering.elementwise()?,
        CollectionKernelPlan::Permute(plan) => lowering.permute(plan)?,
        CollectionKernelPlan::Transpose(plan) => {
            lowering.transpose(plan.m, plan.n, plan.batched)?
        }
        CollectionKernelPlan::TreeReduction(plan) => lowering.reduction(plan)?,
        _ => return Err(not_yet("a plan that is not a tensor-expression kernel")),
    };
    if lowering.state.stages.tail.is_some() {
        if let CollectionKernelPlan::TreeReduction(plan) = plan {
            *reduction_tail_partials = Some(plan.partials);
        }
    }
    let assumptions = super::assumptions::extract_tensor_assumptions(
        kernel,
        &lowering.projection.params,
        prelaunch,
    );
    // A computed reduction operand is written by a lane stage ahead of the fold,
    // which reads it from a scratch the stages share; a reduction tail runs as a
    // lane stage after the fold, over the partial that fold stored to a scratch.
    if !lowering.state.stages.prologue.is_empty() || lowering.state.stages.tail.is_some() {
        let scratch = std::mem::take(&mut lowering.state.stages.scratch);
        let prologue = std::mem::take(&mut lowering.state.stages.prologue);
        let tail = lowering.state.stages.tail.take();
        let assemble = |lane: KernelDomain| {
            let mut builder = radix_kir::build::ProgramBuilder::new(kernel.name, target, tier);
            builder.determinism(determinism);
            for (name, scalar, size) in &scratch {
                builder.scratch(name, *scalar, size.clone(), ScratchInit::Undefined);
            }
            for (index, stage) in prologue.iter().enumerate() {
                builder.stage(
                    Kernel {
                        signature: lowering.projection.params.clone(),
                        domain: lane,
                        name: format!("{}.operand{index}", kernel.name),
                        params: lowering.projection.params.clone(),
                        shared: Vec::new(),
                        private: Vec::new(),
                        body: stage.body.clone(),
                        assumptions: assumptions.clone(),
                    },
                    stage.launch.clone(),
                );
                builder.span(StageSpan::First {
                    reason: SpanReason::Staged,
                });
            }
            // A reduction is cooperative: its lanes share a fold.
            builder.stage(
                Kernel {
                    signature: lowering.projection.params.clone(),
                    domain: KernelDomain::Cooperative,
                    name: kernel.name.to_owned(),
                    params: lowering.projection.params.clone(),
                    shared: Vec::new(),
                    private: Vec::new(),
                    body: body.clone(),
                    assumptions: assumptions.clone(),
                },
                launch.clone(),
            );
            if let Some(stage) = &tail {
                builder.stage(
                    Kernel {
                        signature: lowering.projection.params.clone(),
                        domain: lane,
                        name: format!("{}.tail", kernel.name),
                        params: lowering.projection.params.clone(),
                        shared: Vec::new(),
                        private: Vec::new(),
                        body: stage.body.clone(),
                        assumptions: assumptions.clone(),
                    },
                    stage.launch.clone(),
                );
                builder.span(StageSpan::First {
                    reason: SpanReason::Staged,
                });
            }
            builder.build()
        };
        // The stages' shared writes are proven where they can be; a lane
        // program the validator cannot prove store ownership for runs
        // cooperative, as the axis reduction's stages do.
        return Ok(proven_lane_or_cooperative(
            target,
            assemble(KernelDomain::Lane),
            || assemble(KernelDomain::Cooperative),
        ));
    }
    if lowering.spanned {
        if let Some(program) = split_shift_elementwise(
            &mut lowering,
            &body,
            &launch,
            &assumptions,
            target,
            tier,
            determinism,
        ) {
            return Ok(program);
        }
        // Re-lower without window or local addressing if the proof failed.
        return lower_tensor_kernel_impl(
            kernel,
            prelaunch,
            plan,
            target,
            tier,
            determinism,
            reduction_tail_partials,
            false,
        );
    }
    let build = |domain: KernelDomain, body: Vec<Stmt>| {
        let stage = Kernel {
            signature: lowering.projection.params.clone(),
            domain,
            name: kernel.name.to_owned(),
            params: lowering.projection.params.clone(),
            shared: lowering.shared.clone(),
            private: Vec::new(),
            body,
            assumptions: assumptions.clone(),
        };
        let mut builder = radix_kir::build::ProgramBuilder::new(kernel.name, target, tier);
        builder.determinism(determinism);
        builder.stage(stage, launch.clone());
        for name in wide_buffers(&lowering) {
            builder.wide_buffer(&name);
        }
        builder.build()
    };
    // A reduction is cooperative: its lanes share a fold.
    if shared_fold {
        return Ok(build(KernelDomain::Cooperative, body));
    }
    let program = build(KernelDomain::Lane, body.clone());
    Ok(proven_lane_or_cooperative(target, program, || {
        build(KernelDomain::Cooperative, body)
    }))
}

/// Split only when the ordinary ownership validator proves the generated stores,
/// and state the read windows the loads derive (whole-buffer gathers for a
/// buffer no proof covers).
fn split_shift_elementwise(
    lowering: &mut Lowering<'_>,
    body: &[Stmt],
    launch: &Launch,
    assumptions: &[Expr],
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Option<Program> {
    if !lowering.explicit.is_empty() {
        return None;
    }
    let out = &lowering.projection.outs[0];
    let mut reads_output = false;
    radix_kir::for_each_expr_in_block(body, &mut |e| {
        if let Expr::Load {
            from: Place::Buffer { param, .. },
            ..
        } = e
            && *param == out.name
        {
            reads_output = true;
        }
    });
    if reads_output {
        return None;
    }
    let bytes = lowering.projection.params.iter().find_map(|p| match p {
        Param::Buffer {
            name,
            elem: ElemType::Value(ty),
            ..
        } if *name == out.name => Some(u64::from(ty.size_bytes())),
        _ => None,
    })?;
    let total = match &lowering.domain {
        ResultDomain::Literal { count, .. } => Size::lit(*count),
        ResultDomain::Runtime { buffer, rank, .. } => (0..*rank)
            .map(|axis| Size::extent(buffer, axis))
            .reduce(Size::times)?,
    };
    let lanes = total.clone().div_ceil(Size::lit(u64::from(GROUP)));
    let mut params = lowering.projection.params.clone();
    params.push(Param::Constants {
        name: super::LANE_WINDOW.to_owned(),
        slots: vec![
            radix_kir::param::ConstantSlot::Window(super::LANE_WINDOW.to_owned()),
            radix_kir::param::ConstantSlot::SlabOrigin {
                buffer: out.name.clone(),
            },
        ],
    });
    let stage = Kernel {
        signature: params.clone(),
        domain: KernelDomain::Lane,
        name: lowering.kernel.name.to_owned(),
        params,
        shared: Vec::new(),
        private: Vec::new(),
        body: body.to_vec(),
        assumptions: assumptions.to_vec(),
    };
    let owned = radix_kir::program::OwnedWrite {
        target: radix_kir::program::WriteTarget::Buffer(out.name.clone()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(bytes.checked_mul(u64::from(GROUP))?),
        total_bytes: total.times(Size::lit(bytes)),
    };
    let build = |reads: Vec<radix_kir::program::ReadWindow>| {
        let mut builder = radix_kir::build::ProgramBuilder::new(lowering.kernel.name, target, tier);
        builder.determinism(determinism);
        builder.stage(stage.clone(), launch.clone());
        for name in wide_buffers(lowering) {
            builder.wide_buffer(&name);
        }
        builder.span(StageSpan::SplitLanes {
            range: super::LANE_WINDOW.to_owned(),
            lanes: lanes.clone(),
            owned: vec![owned.clone()],
            reads,
        });
        builder.build()
    };
    // The reads are the windows the loads of the split derive; validation
    // proves each stated one, so the split never states more.
    let reads = radix_kir::lane_read_windows(&build(Vec::new()).stages[0]);
    let program = build(reads);
    radix_kir::validate(&program, target).ok()?;
    Some(program)
}

/// The buffers an elementwise stage addresses at full width: its flat
/// position and every index derived from it are `u64`, so the dispatcher
/// admits a tensor past `INDEX_LIMIT` for it (see `elementwise_grouped`).
fn wide_buffers(lowering: &Lowering<'_>) -> Vec<String> {
    if !lowering.lane_wide {
        return Vec::new();
    }
    lowering
        .projection
        .params
        .iter()
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// A lane program the validator cannot prove store ownership for runs
/// cooperative, as the axis reduction's stages do; a proven one stays a lane
/// program.
fn proven_lane_or_cooperative(
    target: &Target,
    lane: Program,
    cooperative: impl FnOnce() -> Program,
) -> Program {
    let unproven = radix_kir::validate(&lane, target).is_err_and(|errors| {
        errors
            .iter()
            .any(|error| matches!(error, radix_kir::ValidationError::StoreOwnership { .. }))
    });
    if unproven { cooperative() } else { lane }
}

/// One per-element value: its KIR expression and the carrier it is held in.
#[derive(Debug, Clone)]
struct V {
    expr: Expr,
    carrier: Carrier,
}

/// One lane's place in the padded shared tile of a tiled transpose: the batch
/// head, the tile's origin, and the lane's row and column inside it.
#[derive(Debug, Clone)]
struct TileLane {
    head_base: Expr,
    tile_row: Expr,
    tile_col: Expr,
    x: Expr,
    y: Expr,
    rows: Expr,
    cols: Expr,
}

impl TileLane {
    /// The shared index of tile cell (`row`, `col`), one pad column wide.
    fn cell(row: Expr, col: Expr) -> Expr {
        expr::index(expr::add(
            expr::mul(row, expr::lit_u64(TRANSPOSE_TILE_SIDE + 1)),
            col,
        ))
    }

    /// The `step`-th tile row this lane loads: the edge guard, the source index
    /// and the shared cell it is written to.
    fn load(&self, step: u64) -> (Expr, Expr, Expr) {
        let offset = step * TRANSPOSE_TILE_ROWS;
        let y = expr::add(self.y.clone(), expr::lit_u64(offset));
        let row = expr::add(self.tile_row.clone(), y.clone());
        let col = expr::add(self.tile_col.clone(), self.x.clone());
        let cond = expr::and(
            expr::lt(row.clone(), self.rows.clone()),
            expr::lt(col.clone(), self.cols.clone()),
        );
        let source = expr::index(expr::add(
            self.head_base.clone(),
            expr::add(expr::mul(row, self.cols.clone()), col),
        ));
        (cond, source, Self::cell(y, self.x.clone()))
    }

    /// The `step`-th tile row this lane stores transposed: the edge guard, the
    /// result index and the shared cell it reads.
    fn write(&self, step: u64) -> (Expr, Expr, Expr) {
        let y = expr::add(self.y.clone(), expr::lit_u64(step * TRANSPOSE_TILE_ROWS));
        let row = expr::add(self.tile_row.clone(), self.x.clone());
        let col = expr::add(self.tile_col.clone(), y.clone());
        let cond = expr::and(
            expr::lt(row.clone(), self.rows.clone()),
            expr::lt(col.clone(), self.cols.clone()),
        );
        let dest = expr::index(expr::add(
            self.head_base.clone(),
            expr::add(expr::mul(col, self.rows.clone()), row),
        ));
        (cond, dest, Self::cell(self.x.clone(), y))
    }
}

/// What a MIR slot holds.
#[derive(Debug, Clone)]
enum Item {
    /// A scalar, or the element of a tensor at the lane.
    One(V),
    /// The lanes of a register vector.
    Lanes(Vec<V>),
    /// The members of a tuple.
    Many(Vec<Item>),
}

/// An operand before it has a type: a constant takes the type of what it meets.
enum Arg {
    Val(V),
    Float(f64),
    Int(i128),
    Bool(bool),
}

/// One axis of a tensor's shape, by identity: a literal extent, or the
/// interned `IndexExpr` a run-time axis was declared with. Two operands are
/// same-shape when their axes are equal, so `[N]` matches `[N]` and `[N]`
/// does not match `[M]`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Axis {
    Literal(u64),
    Symbol(IndexExpr),
}

impl Axis {
    fn literal(&self) -> Option<u64> {
        match self {
            Self::Literal(count) => Some(*count),
            Self::Symbol(_) => None,
        }
    }
}

/// The literal dimensions of `shape`, when every axis is literal.
fn literal_dims(shape: &[Axis]) -> Option<Vec<u64>> {
    shape.iter().map(Axis::literal).collect()
}

/// The axes of tensor type `ty`, by identity (see [`Axis`]).
fn tensor_axes(context: &radix_mir::MirValidationContext<'_>, ty: MirType) -> Option<Vec<Axis>> {
    let types = context.types.as_table();
    let Type::Tensor(_, shape) = types.get(resolve(types, ty)) else {
        return None;
    };
    let axis = |id: radix_types::IndexId| match types.get_index(id) {
        IndexExpr::Literal(count) => Axis::Literal(*count),
        other => Axis::Symbol(other.clone()),
    };
    match types.get_index(*shape) {
        IndexExpr::Literal(count) => Some(vec![Axis::Literal(*count)]),
        IndexExpr::Tuple(dims) => Some(dims.iter().copied().map(axis).collect()),
        IndexExpr::Runtime(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => Some(vec![axis(*shape)]),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// The element count of a result: the literal count, or the run-time domain
/// whose shape is only known at the call.
#[derive(Debug, Clone)]
enum ResultDomain {
    Literal {
        count: u64,
        /// The literal dimensions of the result's type, when every axis is one.
        dims: Option<Vec<u64>>,
    },
    /// A run-time shaped result buffer: its rank and the identity of each axis.
    Runtime {
        buffer: String,
        rank: u8,
        axes: Vec<Axis>,
    },
}

impl ResultDomain {
    /// The element count of a literal domain. Axis reductions are literal.
    fn literal_count(&self) -> Option<u64> {
        match self {
            Self::Literal { count, .. } => Some(*count),
            Self::Runtime { .. } => None,
        }
    }
}

/// A kernel parameter the body reads.
#[derive(Debug, Clone)]
enum ParamInfo {
    /// A tensor buffer of `count` cells.
    Tensor {
        name: String,
        cell: Cell,
        count: u64,
        /// The identity of each axis of its type, when it has them.
        shape: Option<Vec<Axis>>,
    },
    /// A by-value scalar.
    Scalar {
        name: String,
        carrier: Carrier,
        cell: Cell,
    },
    /// A by-value register vector, bound as `width` consecutive cells.
    Vector { name: String, cell: Cell, width: u8 },
}

/// A result buffer.
#[derive(Clone)]
struct Out {
    name: String,
    cell: Cell,
    count: u64,
    local: Option<MirLocalId>,
    /// Whether the ABI output is a writable tensor parameter rather than a result resource.
    parameter: bool,
    /// The identity of each axis of its type, when it has them.
    shape: Option<Vec<Axis>>,
}

/// The slots of a body: a local or a temporary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Key {
    Local(u32),
    Temp(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotOrigin {
    Parameter(Key),
    OperationResult,
    // A scalar tail value computed after the fold from constants or scalar inputs.
    TailConstant,
}

fn key_of(base: &MirPlaceBase) -> Key {
    match base {
        MirPlaceBase::Local(MirLocalId(id)) => Key::Local(*id),
        MirPlaceBase::Temp(MirTempId(id)) => Key::Temp(*id),
    }
}

/// Whole-slot copies carry provenance; projected copies are refused.
fn copy_source(value: &MirValue) -> Result<Option<Key>, LowerError> {
    match &value.kind {
        MirValueKind::Operand(MirOperand::Temp(temp)) => Ok(Some(Key::Temp(temp.0))),
        MirValueKind::Operand(MirOperand::Place(from)) => {
            if !from.projections.is_empty() {
                return Err(not_yet("a projected copy in a single-operation body"));
            }
            Ok(Some(key_of(&from.base)))
        }
        MirValueKind::Operand(MirOperand::Value(_) | MirOperand::Constant(_))
        | MirValueKind::Closure(_)
        | MirValueKind::Unary { .. }
        | MirValueKind::Binary { .. }
        | MirValueKind::Option(_)
        | MirValueKind::TensorExtent { .. } => Ok(None),
    }
}

/// The literal element index `place` names, when its one projection is a constant index;
/// `None` for a place with no projection or any other projection.
fn literal_element(place: &MirPlace) -> Result<Option<u64>, LowerError> {
    let [
        MirProjection::Index(MirOperand::Constant(constant))
        | MirProjection::ProvenIndex(MirOperand::Constant(constant)),
    ] = place.projections.as_slice()
    else {
        return Ok(None);
    };
    let index = match constant {
        MirConstant::Int(value) => u64::try_from(*value).ok(),
        MirConstant::UInt(value) => Some(*value),
        _ => None,
    };
    let index = index.ok_or_else(|| internal("a constant element index that is not a number"))?;
    Ok(Some(index))
}

/// Parameter bindings and outputs produced by one resource projection.
#[derive(Clone)]
struct Projection {
    params: Vec<Param>,
    infos: BTreeMap<MirLocalId, ParamInfo>,
    fields: HashMap<(MirLocalId, Symbol), ParamInfo>,
    uniforms: BTreeMap<MirLocalId, RecordParam>,
    outs: Vec<Out>,
}

struct ReductionScan {
    origins: BTreeMap<Key, SlotOrigin>,
    tail_from: Option<(usize, Key)>,
    stop: usize,
    operand: MirOperand,
    direct_input: Option<InBuf>,
}

/// Wide-read state exists only while an aligned elementwise group is active.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ElementwiseGroup<E> {
    Scalar,
    Wide {
        base: E,
        lane: u8,
        reads: BTreeMap<String, E>,
        scalar_reads: std::collections::BTreeSet<String>,
    },
}

impl<E> ElementwiseGroup<E> {
    fn wide(base: E) -> Self {
        Self::Wide {
            base,
            lane: 0,
            reads: BTreeMap::new(),
            scalar_reads: std::collections::BTreeSet::new(),
        }
    }

    fn set_lane(&mut self, next: u8) {
        match self {
            Self::Scalar => {}
            Self::Wide { lane, .. } => *lane = next,
        }
    }

    fn cached(&self, name: &str) -> Option<&E> {
        match self {
            Self::Scalar => None,
            Self::Wide { reads, .. } => reads.get(name),
        }
    }

    fn remember_wide(&mut self, name: String, value: E) {
        match self {
            Self::Scalar => {}
            Self::Wide { reads, .. } => {
                reads.insert(name, value);
            }
        }
    }

    fn remember_scalar(&mut self, name: String) {
        match self {
            Self::Scalar => {}
            Self::Wide { scalar_reads, .. } => {
                scalar_reads.insert(name);
            }
        }
    }

    fn finish(&mut self) {
        *self = Self::Scalar;
    }
}

#[derive(Clone)]
struct Lowering<'a> {
    kernel: &'a LaneKernel<'a>,
    spanned: bool,
    /// Whether the stage's lane position is a `u64`: the elementwise stage's
    /// flat index and every read it derives are computed at full width.
    lane_wide: bool,
    is_elementwise: bool,
    class_copy: Option<(MirLocalId, Symbol)>,
    /// Whether the target is the CPU: a workgroup is one lane, so a reduction's folds are
    /// serial (in the same defined order) and its partials are lanes of their own.
    cpu: bool,
    /// The 1D lane workgroup width selected for the target.
    lane_workgroup: u64,
    float64: bool,
    tiled_transpose: bool,
    tiled_transpose_f64: bool,
    /// Per-axis grid limits the tiled transpose's 2D grid and batch axis must fit.
    max_grid: [u64; 3],
    shared: Vec<radix_kir::program::SharedArray>,
    projection: Projection,
    /// Restrict an unequal-result stage to the dependency slice of this output.
    result_root: Option<MirLocalId>,
    state: TensorState<
        Key,
        MirValueId,
        Item,
        Stmt,
        Expr,
        MirOperand,
        (String, ScalarType, Size),
        PendingStage,
    >,
    /// Result buffers the body stored itself, at the one element they hold.
    explicit: std::collections::BTreeSet<String>,
    /// Aligned group base and cached wide reads for the current elementwise group.
    group: ElementwiseGroup<Expr>,
    /// The element count of the result domain.
    domain: ResultDomain,
    /// An axis reduction's facts and the phase being read.
    axis: Option<axis::AxisState>,
    /// Variables whose float value is known finite: what a trapping float
    /// cell's store checked. The lifted extremum drops its NaN selects over
    /// such operands.
    finite_vars: std::collections::BTreeSet<VarId>,
    /// Validated whole-tensor shift views keyed by their `TensorEdgePolicy`
    /// destination slot; each read evaluates the base tensor at the shifted
    /// lane coordinate.
    shift_views: BTreeMap<Key, WholeTensorShiftView>,
    /// Per-lane cached `(coordinates, extents)` of shift-view base parameters,
    /// cleared between lanes in an elementwise group so multiple shifted views
    /// of the same base share one coordinate decomposition.
    shift_coords: BTreeMap<MirLocalId, (Vec<Expr>, Vec<Expr>)>,
}

/// What the statement loop does at one index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadStep {
    /// The stage's own statement: stop before it.
    Stop,
    /// A statement another stage already lowered.
    Skip,
    /// A statement before this stage's first own one.
    Before,
    /// A statement this stage reads.
    Read,
}

/// Which statements of the block a stage reads.
///
/// The variants name the combinations the lowering actually uses, so a stop
/// index and a skip index cannot disagree and "from here on" cannot also
/// "stop before there": the illegal states have no representation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ReadWindow<R> {
    /// Every live statement of the block.
    Whole,
    /// Stop before the reduction's own statement, whose result `roots` names.
    StopBefore { at: usize, roots: R },
    /// Skip the one statement a stage already lowered, then read the rest.
    Skip { skip: usize },
    /// A tail stage: read only the statements from `start` on.
    From { start: usize },
}

/// The frames enclosing the current statement pass.
///
/// The active window is the top of the stack: a stage enters its own window
/// and leaves it on exit, so the enclosing window is never saved in a local
/// and no early return can lose it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReadFrames<R> {
    base: ReadWindow<R>,
    nested: Vec<ReadWindow<R>>,
}

impl<R> ReadFrames<R> {
    fn whole() -> Self {
        Self {
            base: ReadWindow::Whole,
            nested: Vec::new(),
        }
    }

    /// The window the statement loop reads.
    fn top(&self) -> &ReadWindow<R> {
        self.nested.last().unwrap_or(&self.base)
    }

    fn enter(&mut self, window: ReadWindow<R>) {
        self.nested.push(window);
    }

    fn exit(&mut self) {
        self.nested.pop();
    }

    /// A stage that reads the whole block after one statement it lowered.
    fn set_base(&mut self, window: ReadWindow<R>) {
        self.base = window;
    }

    /// Forget every frame: a restart reads the body afresh.
    fn reset(&mut self) {
        self.base = ReadWindow::Whole;
        self.nested.clear();
    }
}

#[cfg(test)]
impl<R> ReadFrames<R> {
    fn with_base(base: ReadWindow<R>) -> Self {
        Self {
            base,
            nested: Vec::new(),
        }
    }

    fn nested_depth(&self) -> usize {
        self.nested.len()
    }

    fn base_window(&self) -> &ReadWindow<R> {
        &self.base
    }

    fn nested_windows(&self) -> &[ReadWindow<R>] {
        &self.nested
    }
}

impl<R> ReadWindow<R> {
    /// What the loop does at `index`: at most one of stop, skip, before, read.
    fn at(&self, index: usize) -> ReadStep {
        match self {
            ReadWindow::Whole => ReadStep::Read,
            ReadWindow::StopBefore { at, .. } => {
                if index == *at {
                    ReadStep::Stop
                } else {
                    ReadStep::Read
                }
            }
            ReadWindow::Skip { skip } => {
                if index == *skip {
                    ReadStep::Skip
                } else {
                    ReadStep::Read
                }
            }
            ReadWindow::From { start } => {
                if index < *start {
                    ReadStep::Before
                } else {
                    ReadStep::Read
                }
            }
        }
    }

    /// The operand liveness is read from, when the window narrows it.
    fn roots(&self) -> Option<&R> {
        match self {
            ReadWindow::StopBefore { roots, .. } => Some(roots),
            ReadWindow::Whole | ReadWindow::Skip { .. } | ReadWindow::From { .. } => None,
        }
    }
}

/// Merge four consecutive, plain stores of the same output at the group's
/// base into one wide store: the raw copy of one wide load re-stores that
/// vector, and four computed lane values pack into one vector. The scalar
/// definitions stay: other statements may still use them.
///
/// The stores move to one position, so every statement between them must be
/// safe to cross: the proven wide loads, their extracts, and computations
/// whose family [`lane_family`] proves fault-free. Anything else, a second
/// output, or an output the group reads keeps the scalar stores.
fn coalesce_copy_stores(
    groups: &mut [Vec<Stmt>],
    output: &str,
    base: &Expr,
    wide_reads: &BTreeMap<String, Expr>,
    families: &BTreeMap<String, bool>,
) {
    if groups.len() != 4 {
        return;
    }
    let mut matches = Vec::new();
    let mut lane_values: Option<Vec<Expr>> = None;
    let mut source = None;
    for (lane, group) in groups.iter().enumerate() {
        let mut found = None;
        // The group's own bindings, in statement order, for value resolution.
        let mut lets: BTreeMap<VarId, Expr> = BTreeMap::new();
        // Family already proved for a binding in this lane, including a
        // refusal. A later use of the same `VarId` reads this instead of the
        // definition, so a shared operand is examined once. `lets` stays the
        // definition itself: raw-copy matching still needs the extract.
        let mut proven: BTreeMap<VarId, Option<bool>> = BTreeMap::new();
        for (index, stmt) in group.iter().enumerate() {
            // Moving stores across other operations could change fault or
            // memory effects. Only the proven load, its extracts, and
            // fault-free computations of their lanes are safe.
            match stmt {
                Stmt::Let {
                    var,
                    value:
                        bound @ Expr::Load {
                            width: AccessWidth::W4,
                            ..
                        },
                } if wide_reads.values().any(|value| *value == Expr::Var(*var)) => {
                    lets.insert(*var, bound.clone());
                }
                Stmt::Let { var, value } => {
                    note_lane_definition_exam();
                    let family = lane_family(value, &lets, &proven, wide_reads, families);
                    // Record the refusal too: a shared faulting binding stays
                    // unproven, and a second use does not walk it again.
                    proven.insert(*var, family);
                    if family.is_none() {
                        return;
                    }
                    lets.insert(*var, value.clone());
                }
                Stmt::Store {
                    target: Place::Buffer { param, .. },
                    ..
                } if param == output => {}
                _ => return,
            }
            if let Stmt::Store {
                target: Place::Buffer { param, .. },
                ..
            } = stmt
            {
                if param == output
                    && !matches!(
                        stmt,
                        Stmt::Store {
                            value: Expr::Var(_),
                            width: AccessWidth::W1,
                            policy: StorePolicy::Plain,
                            ..
                        }
                    )
                {
                    return;
                }
            }
            let Stmt::Store {
                target: Place::Buffer { param, index: at },
                value: Expr::Var(value),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            } = stmt
            else {
                continue;
            };
            if param != output {
                continue;
            }
            // The group's lane offsets are written at either integer width
            // (the lane position is `u64` when `lane_wide`), so the constant
            // is matched by value.
            let at_lane = match at.as_ref() {
                Expr::Arith(ArithOp::Add, left, right) => {
                    left.as_ref() == base
                        && matches!(
                            right.as_ref(),
                            Expr::Const(Constant::Int { value, .. }) if *value == lane as i128
                        )
                }
                other => lane == 0 && other == base,
            };
            if !at_lane || found.is_some() {
                return;
            }
            let defined = lets.get(value).cloned();
            if let Some(Expr::Extract {
                vector,
                lane: extracted,
            }) = defined.as_ref()
                && let Expr::Var(wide) = vector.as_ref()
                && *extracted == lane as u8
                && wide_reads.values().any(|value| *value == Expr::Var(*wide))
            {
                // The lane value is one extract of a shared raw wide load: a
                // copy stores the whole vector without a pack.
                if source.is_some_and(|previous| previous != *wide) {
                    return;
                }
                source = Some(*wide);
            } else {
                // A computed lane value: its definition stays put, so it need
                // not prove anything more; the pack gathers the bound lanes.
                if source.is_some() {
                    return;
                }
                let Some(defined) = defined else { return };
                let values = lane_values.get_or_insert_with(Vec::new);
                if values.len() != lane {
                    return;
                }
                values.push(defined);
            }
            found = Some(index);
        }
        let Some(index) = found else { return };
        matches.push(index);
    }
    let merged = |value| Stmt::Store {
        target: Place::Buffer {
            param: output.to_owned(),
            index: Box::new(base.clone()),
        },
        value,
        width: AccessWidth::W4,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Bytes(16),
    };
    if let Some(source) = source {
        groups[0][matches[0]] = merged(Expr::Var(source));
        for lane in 1..4 {
            groups[lane].remove(matches[lane]);
        }
        return;
    }
    let Some(values) = lane_values else { return };
    if values.len() != 4 {
        return;
    }
    // The pack evaluates at the last store's position, where every lane
    // value is bound; the earlier stores move past fault-free computes only.
    groups[3][matches[3]] = merged(Expr::Pack { lanes: values });
    for lane in 0..3 {
        groups[lane].remove(matches[lane]);
    }
}

/// The value family of a group-local computation, when every sub-expression
/// is provably fault-free: [`Some`] reports the family (`true` float, `false`
/// integer or boolean), [`None`] leaves the computation unproven. The proof
/// matters only for ordering: the merged store moves past these statements,
/// and a fault among them would leave different tensor bytes behind.
///
/// Exact integer arithmetic can leave its carrier and trap, a division can
/// meet a zero divisor, a shift can leave it too, and a plain or trapping
/// conversion can leave its range; each refuses. Float arithmetic, wrapping
/// and bit operations, comparisons, selects of proven arms, and conversions
/// into a float have no fault, and an extract of a proven wide read is a
/// register read.
///
/// `proven` is the family of each binding already examined in this lane, in
/// statement order (`None` is a refusal). A bound [`Expr::Var`] uses that
/// result. A var with no entry is either unknown, which refuses, or a wide
/// load kept only in `lets`, whose definition is walked once per use; that
/// walk is not a lane computation.
fn lane_family(
    expr: &Expr,
    lets: &BTreeMap<VarId, Expr>,
    proven: &BTreeMap<VarId, Option<bool>>,
    wide_reads: &BTreeMap<String, Expr>,
    families: &BTreeMap<String, bool>,
) -> Option<bool> {
    match expr {
        Expr::Const(Constant::Float { .. }) => Some(true),
        Expr::Const(Constant::Int { .. } | Constant::Bool(_)) => Some(false),
        Expr::Var(var) => match proven.get(var) {
            Some(family) => *family,
            None => {
                let defined = lets.get(var)?;
                // Not yet recorded: this use walks the definition. The
                // coalescer records a binding before any later statement, so
                // a shared operand hits `proven` and does not reach here.
                note_lane_definition_exam();
                lane_family(defined, lets, proven, wide_reads, families)
            }
        },
        Expr::ScalarOf(name) => families.get(name).copied(),
        Expr::Extract { vector, .. } => {
            let Expr::Var(wide) = vector.as_ref() else {
                return None;
            };
            // A lane of a proven wide read: its buffer carries the family.
            let buffer = wide_reads
                .iter()
                .find(|(_, value)| **value == Expr::Var(*wide))
                .map(|(name, _)| name)?;
            families.get(buffer).copied()
        }
        Expr::Unary(UnaryOp::Neg, value) => {
            // Float negation cannot fault; negating the integer carrier's
            // lowest value can.
            lane_family(value, lets, proven, wide_reads, families)?.then_some(true)
        }
        Expr::Unary(UnaryOp::Not, value) => {
            lane_family(value, lets, proven, wide_reads, families)?;
            Some(false)
        }
        Expr::Unary(UnaryOp::BitNot, value) => {
            lane_family(value, lets, proven, wide_reads, families)?;
            Some(false)
        }
        Expr::Arith(op, a, b) => lane_arith_family(
            *op,
            lane_family(a, lets, proven, wide_reads, families)?,
            lane_family(b, lets, proven, wide_reads, families)?,
        ),
        Expr::Compare(_, a, b) => {
            lane_family(a, lets, proven, wide_reads, families)?;
            lane_family(b, lets, proven, wide_reads, families)?;
            Some(false)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            lane_family(cond, lets, proven, wide_reads, families)?;
            let float = lane_family(then, lets, proven, wide_reads, families)?;
            (float == lane_family(otherwise, lets, proven, wide_reads, families)?).then_some(float)
        }
        Expr::Fma(a, b, c) => {
            let float = lane_family(a, lets, proven, wide_reads, families)?
                && lane_family(b, lets, proven, wide_reads, families)?
                && lane_family(c, lets, proven, wide_reads, families)?;
            float.then_some(true)
        }
        Expr::Math { args, .. } => {
            args.iter().try_fold(true, |_, arg| {
                lane_family(arg, lets, proven, wide_reads, families).filter(|float| *float)
            })?;
            Some(true)
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            lane_family(value, lets, proven, wide_reads, families)?;
            // Into a float the conversion rounds and never traps; into an
            // integer only a policy without a trap is safe.
            if to.is_float() {
                Some(true)
            } else {
                match policy.kind() {
                    StorePolicyKind::Wrapping | StorePolicyKind::Saturating => Some(false),
                    StorePolicyKind::Plain | StorePolicyKind::Trapping => None,
                }
            }
        }
        // Decimal arithmetic flags `bad`, word operations are legalizer-only,
        // and a bitcast's integer middle ground can trap: none is proven here.
        _ => None,
    }
}

// How many bound definitions `lane_family` walked. A cache hit does not
// count. Tests reset it around one coalescing call.
#[cfg(test)]
thread_local! {
    static LANE_DEFINITION_EXAMS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn note_lane_definition_exam() {
    #[cfg(test)]
    LANE_DEFINITION_EXAMS.with(|exams| exams.set(exams.get().saturating_add(1)));
}

#[cfg(test)]
fn lane_definition_exams() -> u32 {
    LANE_DEFINITION_EXAMS.with(|exams| exams.get())
}

#[cfg(test)]
fn reset_lane_definition_exams() {
    LANE_DEFINITION_EXAMS.with(|exams| exams.set(0));
}

/// The family of `a op b` from the operands' families: float arithmetic is
/// fault-free at every operator, integers only under the wrapping and bit
/// operators whose results stay in the carrier.
fn lane_arith_family(op: ArithOp, a: bool, b: bool) -> Option<bool> {
    if a && b {
        // Float +, -, *, / and every other operator on floats cannot fault.
        return Some(true);
    }
    match op {
        // The ring and bit operators reduce into the carrier word; a shift is
        // only safe when its count is known non-negative, and no range facts
        // are proven here, so both shifts refuse.
        ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
        | ArithOp::BitAnd
        | ArithOp::BitOr
        | ArithOp::BitXor
        | ArithOp::And
        | ArithOp::Or => Some(false),
        // Exact integer +, -, *, << can leave the carrier and trap, integer
        // / and % can meet a zero divisor, and a negative shift count faults.
        ArithOp::Add
        | ArithOp::Sub
        | ArithOp::Mul
        | ArithOp::Shl
        | ArithOp::Shr
        | ArithOp::WrapShl
        | ArithOp::Div
        | ArithOp::Rem => None,
    }
}

impl<'a> Lowering<'a> {
    /// The scope a reduction's fold is realized in: the workgroup's lanes on a GPU, the one lane
    /// of a CPU workgroup alone.
    fn fold_scope(&self) -> FoldScope {
        if self.cpu {
            FoldScope::Serial
        } else {
            FoldScope::Workgroup
        }
    }

    /// The lanes of the workgroup that folds `partials` partials: one per partial on a GPU, a
    /// single lane on the CPU (which folds them all, in the same order).
    fn fold_lanes(&self, partials: u32) -> u64 {
        if self.cpu { 1 } else { u64::from(partials) }
    }

    fn new(
        kernel: &'a LaneKernel<'a>,
        target: &Target,
        plan: &CollectionKernelPlan,
    ) -> Result<Self, LowerError> {
        let mut this = Self {
            kernel,
            spanned: false,
            lane_wide: false,
            is_elementwise: matches!(plan, CollectionKernelPlan::Elementwise),
            class_copy: matches!(plan, CollectionKernelPlan::Elementwise)
                .then(|| pointwise_class_copy(kernel.function))
                .flatten(),
            cpu: target.kind == radix_kir::TargetKind::Cranelift,
            lane_workgroup: lane_workgroup_for_target(target),
            float64: target.supports(Feature::Float64),
            tiled_transpose: target.supports(Feature::WorkgroupBarrier)
                && target.supports(Feature::SharedMemory)
                && target.max_workgroup >= 256
                && target.shared_bytes >= 32 * 33 * 4,
            tiled_transpose_f64: target.supports(Feature::WorkgroupBarrier)
                && target.supports(Feature::SharedMemory)
                && target.supports(Feature::Float64)
                && target.max_workgroup >= 256
                && target.shared_bytes >= 32 * 33 * 8,
            max_grid: target.max_grid,
            shared: Vec::new(),
            projection: Projection {
                params: Vec::new(),
                infos: BTreeMap::new(),
                fields: HashMap::new(),
                uniforms: BTreeMap::new(),
                outs: Vec::new(),
            },
            result_root: None,
            state: TensorState::new(expr::lit_u32(0)),
            explicit: std::collections::BTreeSet::new(),
            group: ElementwiseGroup::Scalar,
            domain: ResultDomain::Literal {
                count: 1,
                dims: None,
            },
            axis: None,
            finite_vars: std::collections::BTreeSet::new(),
            shift_views: BTreeMap::new(),
            shift_coords: BTreeMap::new(),
        };
        this.project(plan)?;
        if !target.supports(Feature::Int64) && !super::params_mention_int64(&this.projection.params)
        {
            super::reject_unsupported_int64_body(kernel, &HashMap::new(), target)?;
        }
        if let Some(views) =
            radix_mir::kernel_shift_view::whole_tensor_shift_views(kernel.function, kernel.context)
                .map_err(|error| not_yet(error.message))?
        {
            if !matches!(plan, CollectionKernelPlan::Elementwise) {
                return Err(not_yet(
                    "a whole-tensor shift view in a non-elementwise tensor kernel",
                ));
            }
            for view in views {
                this.shift_views.insert(key_of(&view.result), view);
            }
        }
        let runtime = this
            .projection
            .outs
            .iter()
            .any(|out| out.count == RUNTIME_SHAPED_ELEMENT_COUNT)
            || this.projection.infos.values().any(|info| {
                matches!(
                    info,
                    ParamInfo::Tensor { count, .. } if *count == RUNTIME_SHAPED_ELEMENT_COUNT
                )
            });
        if runtime && matches!(plan, CollectionKernelPlan::AxisReduction(_)) {
            return Err(not_yet("a run-time shaped axis-reduction plan"));
        }
        Ok(this)
    }

    /// Declare the run-time extent of every axis of a tensor buffer, once.
    fn declare_extents(
        params: &mut Vec<Param>,
        name: &str,
        shape: &[Axis],
    ) -> Result<(), LowerError> {
        for index in 0..shape.len() {
            // target: KIR tensor axes are a u8
            let axis = u8::try_from(index).map_err(|_| impossible("a tensor axis above 255"))?;
            if !params.contains(&Param::extent(name, axis)) {
                params.push(Param::extent(name, axis));
            }
        }
        Ok(())
    }

    // ---- resources --------------------------------------------------------------

    /// Project the resources into KIR parameters, in binding order, and sort them
    /// into the parameters the body reads and the buffers it writes.
    fn project(&mut self, plan: &CollectionKernelPlan) -> Result<(), LowerError> {
        self.projection = self.project_resources(plan)?;
        Ok(())
    }

    fn project_resources(&self, plan: &CollectionKernelPlan) -> Result<Projection, LowerError> {
        let mut params = Vec::new();
        let mut outs = Vec::new();
        let mut infos: BTreeMap<MirLocalId, ParamInfo> = BTreeMap::new();
        let mut fields = HashMap::new();
        let mut uniforms = BTreeMap::new();
        // An axis reduction's result carries the reduced projection.
        let reduces = matches!(plan, CollectionKernelPlan::AxisReduction(_));
        // WHY: Run-time transposes and whole-tensor tree reductions derive their
        // launch geometry from the source parameter's bound extents, so their
        // non-parameter output buffers (returned tensor or partials) carry the
        // run-time marker without extent parameters of their own.
        let runtime_non_param_result = matches!(
            plan,
            CollectionKernelPlan::Transpose(_) | CollectionKernelPlan::TreeReduction(_)
        );
        let types = self.kernel.context.types.as_table();
        let kernel = self.kernel;
        for resource in kernel.signature.resources_by_binding() {
            match resource.kind {
                // Counts that only fed the old emitter's own guards.
                MirKernelResourceKind::TensorElementCount { .. }
                | MirKernelResourceKind::RuntimeExtent
                | MirKernelResourceKind::FaultRecord { .. }
                | MirKernelResourceKind::TensorAxisExtent { .. } => continue,
                MirKernelResourceKind::StorageBuffer => {}
                MirKernelResourceKind::StructParam { .. } if self.class_copy.is_some() => {
                    let local = resource
                        .source_local
                        .ok_or_else(|| internal("a uniform with no parameter"))?;
                    let (param, record) = super::record_param(kernel.context, resource)?;
                    params.push(param);
                    uniforms.insert(local, record);
                    continue;
                }
                other => {
                    return Err(not_yet(format!("the resource kind {}", other.spelling())));
                }
            }
            if resource.reduced_projection.is_some() && !reduces {
                return Err(not_yet("a reduced-count operand of a tensor expression"));
            }
            let name = param_name(resource.binding);
            let written = resource.access != MirKernelResourceAccess::Read;
            let field = resource.source_field();
            let param_ty = radix_mir::class_param::resource_tensor_type(
                resource.source_local,
                field,
                kernel.function,
                kernel.context,
            );
            if field.is_some() && (self.class_copy.is_none() || param_ty.is_none()) {
                return Err(not_yet(
                    "a class tensor field outside a pointwise class copy",
                ));
            }
            if resource.element_count == RUNTIME_SHAPED_ELEMENT_COUNT
                && let Some(local) = resource.source_local
                && let Ok(rank) =
                    super::extents::tensor_rank(kernel.function, kernel.context, Some(local))
            {
                for axis in 0..rank {
                    params.push(Param::extent(&name, axis));
                }
            }
            // A resource whose source is a parameter is read (and possibly
            // written) through it; any other written resource is a result.
            if let (Some(local), Some(ty)) = (
                resource.source_local,
                param_ty.or_else(|| {
                    (!written)
                        .then(|| {
                            resource
                                .source_local
                                .and_then(|local| local_type(kernel.function, local))
                        })
                        .flatten()
                }),
            ) {
                let info = self.project_parameter(resource, ty, &name, written, &mut params)?;
                if written
                    && let ParamInfo::Tensor {
                        cell, count, shape, ..
                    } = &info
                {
                    outs.push(Out {
                        name: name.clone(),
                        cell: *cell,
                        count: *count,
                        // A field store uses its own binding, not the slot of its parent class.
                        local: field.is_none().then_some(local),
                        parameter: true,
                        shape: shape.clone(),
                    });
                }
                if let Some(field) = field {
                    fields.insert((local, field), info);
                } else {
                    infos.insert(local, info);
                }
            } else if written {
                if resource.element_count == RUNTIME_SHAPED_ELEMENT_COUNT
                    && !runtime_non_param_result
                {
                    return Err(not_yet("a run-time shaped result that is not a parameter"));
                }
                if tensor_element(kernel.context, resource.element_ty).is_some()
                    || vector_shape(types, resource.element_ty).is_some()
                {
                    return Err(not_yet("a result whose cells are tensors or vectors"));
                }
                if non_native_width(types, resource.element_ty).is_some() {
                    return Err(not_yet(
                        "a bit-packed tensor<uK|iK> result of a tensor-expression kernel",
                    ));
                }
                if record_tensor(kernel.context, resource.element_ty)?.is_some() {
                    return Err(not_yet("a record result of a tensor-expression kernel"));
                }
                let cell = cell(types, resource.element_ty)?;
                params.push(Param::buffer(
                    &name,
                    ElemType::Value(KirType::Scalar(cell.scalar)),
                    Access::Write,
                ));
                let shape = resource
                    .source_local
                    .and_then(|local| local_type(kernel.function, local))
                    .and_then(|ty| tensor_axes(kernel.context, ty));
                outs.push(Out {
                    name,
                    cell,
                    count: resource.element_count,
                    local: resource.source_local,
                    parameter: false,
                    shape,
                });
            } else {
                return Err(internal("a read resource with no source parameter"));
            }
        }
        if outs.is_empty() {
            return Err(internal("a tensor expression with no result"));
        }
        Ok(Projection {
            params,
            outs,
            infos,
            fields,
            uniforms,
        })
    }

    /// Project one source parameter without committing the enclosing projection.
    fn project_parameter(
        &self,
        resource: &radix_mir::MirKernelResource,
        ty: MirType,
        name: &str,
        written: bool,
        params: &mut Vec<Param>,
    ) -> Result<ParamInfo, LowerError> {
        let kernel = self.kernel;
        let types = kernel.context.types.as_table();
        let access = if written {
            Access::ReadWrite
        } else {
            Access::Read
        };
        let info = if let Some(element) = tensor_element(kernel.context, ty) {
            if non_native_width(types, element).is_some() {
                // A bit-packed element decodes per read (the lane
                // body's packed read); the tensor-expression plans
                // stay fail-closed until their own wave names them.
                return Err(not_yet(
                    "a bit-packed tensor<uK|iK> element in a tensor-expression kernel",
                ));
            }
            if record_tensor(kernel.context, element)?.is_some() {
                return Err(not_yet("a record element in a tensor-expression kernel"));
            }
            let cell = cell(types, element)?;
            let shape = tensor_axes(kernel.context, ty);
            params.push(Param::buffer(
                name,
                ElemType::Value(KirType::Scalar(cell.scalar)),
                access,
            ));
            if resource.element_count == RUNTIME_SHAPED_ELEMENT_COUNT
                && let Some(axes) = &shape
            {
                Self::declare_extents(params, name, axes)?;
            }
            ParamInfo::Tensor {
                name: name.to_owned(),
                cell,
                count: resource.element_count,
                shape,
            }
        } else if let Some(shape) = vector_shape(types, ty) {
            if written {
                return Err(not_yet("a by-value vector parameter that is written"));
            }
            let cell = cell(types, shape.element)?;
            // The lanes pack tightly into the parameter's own slot.
            params.push(Param::buffer(
                name,
                ElemType::Value(KirType::Scalar(cell.scalar)),
                Access::Read,
            ));
            ParamInfo::Vector {
                name: name.to_owned(),
                cell,
                width: shape.width,
            }
        } else {
            if written {
                return Err(not_yet("a by-value scalar parameter that is written"));
            }
            let cell = cell(types, ty)?;
            params.push(Param::Scalar {
                name: name.to_owned(),
                ty: KirType::Scalar(cell.scalar),
            });
            ParamInfo::Scalar {
                name: name.to_owned(),
                carrier: carrier(types, ty)?,
                cell,
            }
        };
        Ok(info)
    }

    // ---- emission ---------------------------------------------------------------

    fn bind(&mut self, value: Expr) -> Expr {
        let first = self.state.allocate(1);
        let var = VarId(first);
        self.state.stmts.push(Stmt::Let { var, value });
        Expr::Var(var)
    }

    fn bind_v(&mut self, v: V) -> V {
        let expr = match v.expr {
            // A leaf needs no name.
            Expr::Const(_) | Expr::Var(_) | Expr::ScalarOf(_) => v.expr,
            other => self.bind(other),
        };
        V {
            expr,
            carrier: v.carrier,
        }
    }

    // ---- the result domain --------------------------------------------------------

    /// The element count every result shares, and the lane position.
    fn domain_of_results(&mut self) -> Result<(), LowerError> {
        let count = self.projection.outs[0].count;
        if self.projection.outs.iter().any(|out| out.count != count) {
            return Err(not_yet("results of different element counts"));
        }
        self.domain = if count == RUNTIME_SHAPED_ELEMENT_COUNT {
            let out = &self.projection.outs[0];
            let Some(axes) = out.shape.clone().filter(|_| out.local.is_some()) else {
                return Err(not_yet(
                    "a run-time shaped result that is not a tensor parameter",
                ));
            };
            // target: KIR tensor axes are a u8
            let rank =
                u8::try_from(axes.len()).map_err(|_| impossible("a tensor axis above 255"))?;
            ResultDomain::Runtime {
                buffer: out.name.clone(),
                rank,
                axes,
            }
        } else {
            ResultDomain::Literal {
                count,
                dims: self.projection.outs[0]
                    .shape
                    .as_deref()
                    .and_then(literal_dims),
            }
        };
        Ok(())
    }

    /// The position `group * group_size + thread` of the lane as a `u32`: the
    /// element counts of these kernels are `u32` words, and the launch covers
    /// no more lanes than that.
    fn lane_position() -> Expr {
        expr::index(expr::add(
            expr::mul(expr::group_x(), expr::group_size_x()),
            expr::thread_x(),
        ))
    }

    // ---- elementwise --------------------------------------------------------------

    fn elementwise(&mut self) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        let result = self.elementwise_grouped();
        self.group.finish();
        result
    }

    fn elementwise_grouped(&mut self) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        self.domain_of_results()?;
        let single = self.domain.literal_count() == Some(1);
        if self.domain.literal_count().is_some_and(|count| count <= 1) {
            self.spanned = false;
        }
        // A full group of four elements per lane; the last group of a count
        // that is not a multiple of four runs a scalar remainder.
        let literal = self.domain.literal_count();
        let wide = literal.is_some_and(|count| count.is_multiple_of(u64::from(GROUP)));
        let launch = match &self.domain {
            ResultDomain::Literal { count, .. } => {
                let count = u32::try_from(*count)
                    // target: a launch grid is indexed by 32-bit lanes
                    .map_err(|_| impossible("a result of more than 2^32 - 1 elements"))?;
                if count == 1 {
                    Launch::linear(Size::lit(1), Size::lit(1))
                } else if count == 0 {
                    // The lane guard returns before any empty-buffer access.
                    Launch::linear(Size::lit(1), Size::lit(1))
                } else {
                    let lanes = u64::from(count).div_ceil(u64::from(GROUP));
                    let width = self.lane_workgroup;
                    Launch::linear(Size::lit(width), Size::lit(lanes.div_ceil(width)))
                }
            }
            ResultDomain::Runtime { buffer, rank, .. } => {
                let total = (0..*rank)
                    .map(|axis| Size::extent(buffer, axis))
                    .reduce(Size::times)
                    .ok_or_else(|| internal("a run-time result of rank zero"))?;
                let lanes = total.div_ceil(Size::lit(u64::from(GROUP)));
                let width = Size::lit(self.lane_workgroup);
                Launch::linear(width.clone(), lanes.div_ceil(width))
            }
        };
        let mut prologue = Vec::new();
        if single {
            self.state.lane = expr::lit_u32(0);
            let returned = self.statements()?;
            self.store_results(&returned)?;
            let mut body = std::mem::take(&mut self.state.stmts);
            body.extend(prologue);
            return Ok((body, launch, false));
        }
        // The flat position, the element count and every index derived from
        // them are `u64`: a result of more than `INDEX_LIMIT` elements (a
        // 65,536 x 65,536 stencil) is addressed without a 32-bit intermediate,
        // and the stage's buffers are declared wide below.
        self.lane_wide = true;
        // Widen each operand before arithmetic: the number of grouped
        // positions can exceed the range of a u32 even on an unspanned launch.
        let local_position = expr::add(
            expr::mul(
                expr::convert(expr::group_x(), ScalarType::U64),
                expr::convert(expr::group_size_x(), ScalarType::U64),
            ),
            expr::convert(expr::thread_x(), ScalarType::U64),
        );
        let position = if self.spanned {
            // The partition's window `[first, end)` is two `u32` words; the
            // window's start joins the group's own lanes in a `u64` carrier.
            let window = expr::range_of(super::LANE_WINDOW);
            let first = expr::convert(expr::extract(window.clone(), 0), ScalarType::U64);
            let end = expr::convert(expr::extract(window, 1), ScalarType::U64);
            let position = self.bind(expr::add(local_position, first));
            self.state.stmts.push(Stmt::If {
                cond: expr::ge(position.clone(), end),
                then_block: vec![Stmt::Return],
                else_block: Vec::new(),
            });
            position
        } else {
            self.bind(local_position)
        };
        let past = match &self.domain {
            ResultDomain::Literal { count, .. } => expr::lit_u64(*count),
            ResultDomain::Runtime { buffer, rank, .. } => (0..*rank)
                .map(|axis| expr::convert(expr::extent_of(buffer, axis), ScalarType::U64))
                .reduce(expr::mul)
                .ok_or_else(|| internal("a run-time result of rank zero"))?,
        };
        // The group count, rounded up so the scalar remainder has a lane:
        // `past / 4 + (past % 4 != 0)`. The sum `past + 3` would overflow
        // for a count above `u64::MAX - 3`, and a target that computes
        // integers at their declared width wraps it instead of faulting.
        let quotient = expr::div(past.clone(), expr::lit_u64(u64::from(GROUP)));
        let remainder = expr::rem(past.clone(), expr::lit_u64(u64::from(GROUP)));
        let lanes = expr::add(
            quotient,
            expr::select(
                expr::ne(remainder, expr::lit_u64(0)),
                expr::lit_u64(1),
                expr::lit_u64(0),
            ),
        );
        prologue.push(Stmt::If {
            cond: expr::ge(position.clone(), lanes),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
        let base_form = expr::mul(position.clone(), expr::lit_u64(u64::from(GROUP)));
        let base = self.bind(base_form.clone());
        // A multiple-of-four element index alone is not a byte-alignment proof.
        // The runtime binds buffer bases at 16-byte aligned offsets (the
        // same contract used by product::group_align and session_args).
        if wide
            && super::vectorize::multiple_of_group(
                &base_form,
                &HashMap::new(),
                &HashMap::new(),
                &mut std::collections::HashSet::new(),
            )
        {
            self.group = ElementwiseGroup::wide(base.clone());
        }
        // The position and base were bound first; keep them ahead of the guard.
        let bound = std::mem::take(&mut self.state.stmts);
        // The four copies of the body, each at its own element of the group.
        let mut copies = Vec::new();
        let mut groups = Vec::new();
        for lane in 0..GROUP {
            self.group.set_lane(lane as u8);
            self.state.slots.clear();
            self.state.values.clear();
            self.shift_coords.clear();
            self.state.lane = expr::add(base.clone(), expr::lit_u64(u64::from(lane)));
            let returned = self.statements()?;
            self.store_results(&returned)?;
            let at = expr::add(base.clone(), expr::lit_u64(u64::from(lane)));
            // A whole literal group needs no tail guard; any other group may
            // hold fewer than four elements in the result.
            if wide {
                groups.push(std::mem::take(&mut self.state.stmts));
            } else {
                copies.push(Stmt::If {
                    cond: expr::lt(at, past.clone()),
                    then_block: std::mem::take(&mut self.state.stmts),
                    else_block: Vec::new(),
                });
            }
        }
        // With multiple outputs a later scalar computation or store can trap;
        // moving this output's later writes ahead of it would change effects.
        if wide
            && self.projection.outs.len() == 1
            && let ElementwiseGroup::Wide {
                reads,
                scalar_reads,
                ..
            } = &self.group
        {
            let families: BTreeMap<String, bool> = self
                .projection
                .infos
                .values()
                .filter_map(|info| match info {
                    ParamInfo::Tensor { name, cell, .. } | ParamInfo::Scalar { name, cell, .. } => {
                        Some((name.clone(), cell.scalar.is_float()))
                    }
                    _ => None,
                })
                .collect();
            for out in &self.projection.outs {
                // A wide pack is a four-byte f32 or i32 store. A bool cell is
                // one byte, so the same merge would claim a 16-byte fact four
                // bytes from the base, and PTX has no wide store for it. The
                // lane family has to be that cell: a comparison's flag is not
                // an f32 lane. A trapping integer policy stays on its scalar
                // store, where the check still runs.
                let lanes_match =
                    families.get(&out.name).copied() == Some(out.cell.scalar.is_float());
                if !scalar_reads.contains(&out.name)
                    && !reads.contains_key(&out.name)
                    && lanes_match
                    && out.cell.policy == StorePolicy::Plain
                    && matches!(out.cell.scalar, ScalarType::F32 | ScalarType::I32)
                {
                    coalesce_copy_stores(&mut groups, &out.name, &base, reads, &families);
                }
            }
        }
        copies.extend(groups.into_iter().flatten());
        let mut body = bound;
        body.extend(prologue);
        body.extend(copies);
        Ok((body, launch, false))
    }

    /// Interpret the block's statements; the items its terminator returns.
    /// Read the block's statements under `window`, restoring the enclosing
    /// window afterwards.
    ///
    /// The restore happens whatever `body` returns, so a refused statement
    /// cannot leave a later stage reading another stage's span.
    fn in_read_window<T>(
        &mut self,
        window: ReadWindow<MirOperand>,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.state.window.enter(window);
        let out = body(self);
        self.state.window.exit();
        out
    }

    fn statements(&mut self) -> Result<Vec<Item>, LowerError> {
        let function = self.kernel.function;
        let [block] = function.blocks.as_slice() else {
            return Err(not_yet("a tensor expression of more than one block"));
        };
        let live = self.live(block);
        for (index, (statement, live)) in block.statements.iter().zip(live).enumerate() {
            // An axis reduction's first phase ends at the reduction.
            match self.state.window.top().at(index) {
                ReadStep::Stop => return Ok(Vec::new()),
                // A statement another stage already lowered, and one before a
                // tail stage's own: neither is this stage's to read.
                ReadStep::Skip | ReadStep::Before => continue,
                ReadStep::Read => {}
            }
            // A statement nothing reads computes nothing a result needs.
            if !live {
                continue;
            }
            match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    let hint = self.value_carrier(value.ty);
                    let item = self.value(value, hint)?;
                    self.state.values.insert(value.id, item.clone());
                    self.write(place, item)?;
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    if destination.is_none()
                        && let Some((key, source)) = projected_copy_operands(call)
                        && Some(key) == self.class_copy
                    {
                        self.store_class_copy(key, source)?;
                        continue;
                    }
                    let Some(place) = destination else {
                        return Err(internal("a tensor operation with no destination"));
                    };
                    let item = if place.projections.is_empty()
                        && let Some(view) = self.shift_views.get(&key_of(&place.base)).cloned()
                    {
                        self.shift_view_read(&view)?
                    } else {
                        self.runtime_call(call)?
                    };
                    self.write(place, item)?;
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    let radix_mir::MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                        return Err(not_yet("an aggregate with named or keyed fields"));
                    };
                    let mut items = Vec::with_capacity(fields.len());
                    for field in fields {
                        let radix_mir::MirAggregateItem::Operand(operand) = field else {
                            return Err(not_yet("a spread in an aggregate"));
                        };
                        let hint = None;
                        items.push(self.item(operand, hint)?);
                    }
                    let item = match aggregate.kind {
                        radix_mir::MirAggregateKind::Tuple => Item::Many(items),
                        radix_mir::MirAggregateKind::Vector => {
                            let mut lanes = Vec::with_capacity(items.len());
                            for item in items {
                                let Item::One(v) = item else {
                                    return Err(not_yet("a vector of non-scalar lanes"));
                                };
                                lanes.push(v);
                            }
                            Item::Lanes(lanes)
                        }
                        _ => return Err(not_yet("an aggregate other than a tuple or vector")),
                    };
                    self.write(destination, item)?;
                }
                MirStatementKind::Call { .. } => {
                    return Err(not_yet("a call in a tensor expression"));
                }
            }
        }
        if self.result_root.is_some() {
            return Ok(Vec::new());
        }
        match &block.terminator.kind {
            MirTerminatorKind::Return(None) => Ok(Vec::new()),
            MirTerminatorKind::Return(Some(operand)) => {
                let hint = self.value_carrier(self.kernel.function.return_ty);
                let item = self.item(operand, hint)?;
                Ok(match item {
                    Item::Many(items) => items,
                    other => vec![other],
                })
            }
            _ => Err(not_yet("a tensor expression that does not return")),
        }
    }

    /// Which statements of `block` a result (or a later live statement) reads.
    fn live(&self, block: &radix_mir::MirBlock) -> Vec<bool> {
        let mut live_projection = LiveProjection::new();
        if let Some(root) = self.result_root {
            live_projection.read_key(Key::Local(root.0));
        } else if !read_window_root(&self.state.window, &mut live_projection) {
            for out in &self.projection.outs {
                if let Some(local) = out.local {
                    live_projection.read_key(Key::Local(local.0));
                }
            }
            if let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind {
                read_live_operand(operand, &mut live_projection);
            }
        }
        let mut live = vec![false; block.statements.len()];
        for (index, statement) in block.statements.iter().enumerate().rev() {
            if let MirStatementKind::RuntimeCall {
                destination: None,
                call,
            } = &statement.kind
                && let Some((key, source)) = projected_copy_operands(call)
                && Some(key) == self.class_copy
            {
                live[index] = true;
                read_live_operand(source, &mut live_projection);
                continue;
            }
            let (destination, own_value) = match &statement.kind {
                MirStatementKind::Assign { place, value } => (Some(place), Some(value.id)),
                MirStatementKind::RuntimeCall { destination, .. } => (destination.as_ref(), None),
                MirStatementKind::Construct { destination, .. } => (Some(destination), None),
                MirStatementKind::Call { .. } => (None, None),
            };
            let used = live_projection.used(
                destination.map(|place| key_of(&place.base)).as_ref(),
                own_value.as_ref(),
            );
            if !used {
                continue;
            }
            live[index] = true;
            match &statement.kind {
                MirStatementKind::Assign { value, .. } => match &value.kind {
                    MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                        read_live_operand(operand, &mut live_projection);
                    }
                    MirValueKind::Binary { lhs, rhs, .. } => {
                        read_live_operand(lhs, &mut live_projection);
                        read_live_operand(rhs, &mut live_projection);
                    }
                    _ => {}
                },
                MirStatementKind::RuntimeCall { destination, call } => {
                    // A validated whole-tensor shift view reads its base
                    // parameter directly at the shifted lane coordinate; its
                    // upstream `TensorShift` and offsets-list construct need
                    // not run.
                    let is_shift_view = destination.as_ref().is_some_and(|place| {
                        place.projections.is_empty()
                            && self.shift_views.contains_key(&key_of(&place.base))
                    });
                    // Past the reduction its result is read from the stage
                    // that folded it, not recomputed from its operand.
                    if !is_shift_view && !self.reads_reduced(call) {
                        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorExpand)
                        {
                            // The second operand is a shape witness only; never
                            // force value liveness on an unread witness producer.
                            if let Some(source) = call.args.first() {
                                read_live_operand(source, &mut live_projection);
                            }
                        } else {
                            for operand in &call.args {
                                read_live_operand(operand, &mut live_projection);
                            }
                        }
                    }
                }
                MirStatementKind::Construct { aggregate, .. } => {
                    if let radix_mir::MirAggregateFields::Ordered(fields) = &aggregate.fields {
                        for field in fields {
                            let (radix_mir::MirAggregateItem::Operand(operand)
                            | radix_mir::MirAggregateItem::Spread(operand)) = field;
                            read_live_operand(operand, &mut live_projection);
                        }
                    }
                }
                MirStatementKind::Call { .. } => {}
            }
        }
        live
    }

    /// Store every result: a result with a source local holds that slot's final
    /// value; the rest take the returned items in order.
    fn store_results(&mut self, returned: &[Item]) -> Result<(), LowerError> {
        let mut returned = returned.iter();
        let count = self.projection.outs.len();
        for index in 0..count {
            let (name, cell, local, cells) = {
                let out = &self.projection.outs[index];
                (out.name.clone(), out.cell, out.local, out.count)
            };
            // The reduction's own result was stored by the stage that folded it.
            if self.axis_stored(index)? {
                continue;
            }
            // A result the body wrote element by element was stored there.
            if self.explicit.contains(&name) {
                continue;
            }
            let item = match local {
                Some(local) if self.state.slots.contains_key(&Key::Local(local.0)) => {
                    self.state.slots[&Key::Local(local.0)].clone()
                }
                Some(_) | None => returned
                    .next()
                    .cloned()
                    .ok_or_else(|| internal("a result no statement defines"))?,
            };
            let Item::One(v) = item else {
                return Err(internal("a result that is not one value per element"));
            };
            let stored = self.fit(v, cell)?;
            // A full-shape result stores at the lane's position; an axis
            // reduction's computed reduced-shape result at the position's
            // projection (every position of a cell holds the same value).
            let mut position = self.axis_store_index(cells)?;
            if self.spanned {
                let origin = expr::extract(expr::slab_origin_of(&name), 0);
                position = Expr::arith(
                    ArithOp::WrapSub,
                    expr::convert(position, ScalarType::U64),
                    origin,
                );
            }
            let store = Stmt::Store {
                target: Place::Buffer {
                    param: name,
                    index: Box::new(position),
                },
                value: stored,
                width: AccessWidth::W1,
                policy: cell.policy,
                align: radix_kir::AlignFact::Element,
            };
            if let Some(cond) = self.axis_store_guard(cells)? {
                self.state.stmts.push(Stmt::If {
                    cond,
                    then_block: vec![store],
                    else_block: Vec::new(),
                });
            } else {
                self.state.stmts.push(store);
            }
        }
        Ok(())
    }

    /// Store the computed cell into the already-bound field buffer. Do not set the
    /// parent local or pass the source as a replacement result buffer.
    fn store_class_copy(
        &mut self,
        key: (MirLocalId, Symbol),
        source: &MirOperand,
    ) -> Result<(), LowerError> {
        let Some(ParamInfo::Tensor { name, cell, .. }) = self.projection.fields.get(&key).cloned()
        else {
            return Err(internal("a class copy with no tensor field binding"));
        };
        if !self.projection.outs.iter().any(|out| out.name == name) {
            return Err(internal("a class copy with no writable binding"));
        }
        let Item::One(value) = self.item(source, Some(cell.carrier))? else {
            return Err(not_yet("a class copy of a non-scalar tensor cell"));
        };
        self.state.stmts.push(Stmt::Store {
            target: Place::Buffer {
                param: name.clone(),
                index: Box::new(self.state.lane.clone()),
            },
            value: self.fit(value, cell)?,
            width: AccessWidth::W1,
            policy: cell.policy,
            align: radix_kir::AlignFact::Element,
        });
        self.explicit.insert(name);
        Ok(())
    }

    /// `value` as the carrier of `cell`.
    fn fit(&self, v: V, cell: Cell) -> Result<Expr, LowerError> {
        if v.carrier == cell.carrier {
            Ok(v.expr)
        } else {
            Err(internal(format!(
                "a {:?} value stored into a {:?} cell",
                v.carrier, cell.carrier
            )))
        }
    }

    fn write(&mut self, place: &MirPlace, item: Item) -> Result<(), LowerError> {
        if let Some(index) = literal_element(place)? {
            return self.store_element(place, index, item);
        }
        if !place.projections.is_empty() {
            return Err(not_yet("a store through a place projection"));
        }
        self.state.slots.insert(key_of(&place.base), item);
        Ok(())
    }

    /// Store `item` into the one element a one-element tensor parameter holds. The body
    /// writes that element itself, so [`Self::store_results`] does not repeat it. A
    /// parameter of more than one element has no single value for a literal index, and is
    /// refused by name.
    fn store_element(
        &mut self,
        place: &MirPlace,
        index: u64,
        item: Item,
    ) -> Result<(), LowerError> {
        let MirPlaceBase::Local(local) = place.base else {
            return Err(not_yet("an element store through a temporary"));
        };
        let Some(ParamInfo::Tensor {
            name, cell, count, ..
        }) = self.projection.infos.get(&local).cloned()
        else {
            return Err(not_yet("an element store into something but a tensor"));
        };
        if count != 1 || index != 0 {
            return Err(not_yet(
                "an element store into a tensor of more than one element",
            ));
        }
        let Item::One(v) = item else {
            return Err(not_yet("an element store of a vector or a tuple"));
        };
        let value = self.fit(v, cell)?;
        self.state.stmts.push(Stmt::Store {
            target: Place::Buffer {
                param: name.clone(),
                index: Box::new(expr::lit_u32(0)),
            },
            value,
            width: AccessWidth::W1,
            policy: cell.policy,
            align: radix_kir::AlignFact::Element,
        });
        self.explicit.insert(name);
        Ok(())
    }

    /// The carrier a value of type `ty` has, for a constant that takes it.
    fn value_carrier(&self, ty: MirType) -> Option<Carrier> {
        let types = self.kernel.context.types.as_table();
        if vector_shape(types, ty).is_some() {
            return None;
        }
        match tensor_element(self.kernel.context, ty) {
            Some(element) => cell(types, element).ok().map(|cell| cell.carrier),
            None => carrier(types, ty).ok(),
        }
    }

    // ---- values -------------------------------------------------------------------

    fn value(&mut self, value: &MirValue, hint: Option<Carrier>) -> Result<Item, LowerError> {
        match &value.kind {
            MirValueKind::Operand(operand) => self.item(operand, hint),
            MirValueKind::Unary { op, operand } => {
                let arg = self.arg(operand)?;
                let v = self.settle_one(arg, hint)?;
                let out = self.unary(*op, v)?;
                Ok(Item::One(self.bind_v(out)))
            }
            MirValueKind::Binary { op, lhs, rhs } => {
                let (a, b) = self.pair(lhs, rhs, hint)?;
                let out = self.binary(*op, a, b, Some(value.ty))?;
                Ok(Item::One(self.bind_v(out)))
            }
            _ => Err(not_yet(
                "a value other than an operand, a unary or a binary",
            )),
        }
    }

    /// An operand as a constant-or-value.
    fn arg(&mut self, operand: &MirOperand) -> Result<Arg, LowerError> {
        match operand {
            MirOperand::Constant(MirConstant::Float(value)) => Ok(Arg::Float(*value)),
            MirOperand::Constant(MirConstant::Int(value)) => Ok(Arg::Int(i128::from(*value))),
            MirOperand::Constant(MirConstant::UInt(value)) => Ok(Arg::Int(i128::from(*value))),
            MirOperand::Constant(MirConstant::Bool(value)) => Ok(Arg::Bool(*value)),
            MirOperand::Constant(_) => Err(not_yet("a constant that is not a number or a flag")),
            other => match self.item(other, None)? {
                Item::One(v) => Ok(Arg::Val(v)),
                _ => Err(not_yet("a vector or tuple where one value is read")),
            },
        }
    }

    /// An operand as a whole item (a constant needs `hint` for its type).
    fn item(&mut self, operand: &MirOperand, hint: Option<Carrier>) -> Result<Item, LowerError> {
        match operand {
            MirOperand::Constant(_) => {
                let arg = self.arg(operand)?;
                Ok(Item::One(self.settle_one(arg, hint)?))
            }
            MirOperand::Temp(temp) => self.slot(Key::Temp(temp.0)),
            MirOperand::Value(id) => self
                .state
                .values
                .get(id)
                .cloned()
                .ok_or_else(|| internal("a value used outside its block")),
            MirOperand::Place(place) => self.place(place),
        }
    }

    fn slot(&self, key: Key) -> Result<Item, LowerError> {
        self.state
            .slots
            .get(&key)
            .cloned()
            .ok_or_else(|| internal("a slot read before it is written"))
    }

    fn place(&mut self, place: &MirPlace) -> Result<Item, LowerError> {
        let key = key_of(&place.base);
        let base = match (&place.base, self.state.slots.get(&key)) {
            (_, Some(item)) => Some(item.clone()),
            (MirPlaceBase::Local(local), None) => {
                return self.param(*local, &place.projections);
            }
            (MirPlaceBase::Temp(_), None) => {
                return Err(internal("a temporary read before it is written"));
            }
        };
        match (base, place.projections.as_slice()) {
            (Some(item), []) => Ok(item),
            (Some(Item::Many(items)), [_]) => {
                let index = literal_element(place)?.and_then(|i| usize::try_from(i).ok());
                index
                    .and_then(|i| items.get(i).cloned())
                    .ok_or_else(|| not_yet("a non-literal or out-of-bounds tuple member"))
            }
            (Some(Item::Lanes(lanes)), [MirProjection::VectorLane(lane)]) => lanes
                .get(usize::from(*lane))
                .cloned()
                .map(Item::One)
                .ok_or_else(|| internal("a vector lane past the vector's width")),
            _ => Err(not_yet("a projection of a computed value")),
        }
    }

    /// A read of parameter `local` through `projections`.
    fn param(
        &mut self,
        local: MirLocalId,
        projections: &[MirProjection],
    ) -> Result<Item, LowerError> {
        let (info, projections) = if self.class_copy.is_some()
            && let [MirProjection::Field(field)] = projections
        {
            if let Some(info) = self.projection.fields.get(&(local, *field)) {
                (info, &[][..])
            } else if let Some(record) = self.projection.uniforms.get(&local)
                && let Some(leaf) = record.fields.iter().find(|leaf| leaf.path == [*field])
                && let RecordFieldKind::Scalar { carrier, scalar } = leaf.kind
            {
                return Ok(Item::One(V {
                    expr: widen(expr::field_of(&record.name, &leaf.field), scalar, carrier),
                    carrier,
                }));
            } else {
                return Err(not_yet(
                    "a class-field read without a scalar or tensor binding",
                ));
            }
        } else {
            (
                self.projection
                    .infos
                    .get(&local)
                    .ok_or_else(|| internal("a local read before it is written"))?,
                projections,
            )
        };
        match (info.clone(), projections) {
            (
                ParamInfo::Scalar {
                    name,
                    carrier,
                    cell,
                },
                [],
            ) => Ok(Item::One(V {
                expr: widen(Expr::ScalarOf(name), cell.scalar, carrier),
                carrier,
            })),
            (ParamInfo::Vector { name, cell, width }, []) => {
                let lanes = (0..u32::from(width))
                    .map(|lane| self.load(&name, cell, expr::lit_u32(lane)))
                    .collect();
                Ok(Item::Lanes(lanes))
            }
            (ParamInfo::Vector { name, cell, width }, [MirProjection::VectorLane(lane)]) => {
                if *lane >= width {
                    return Err(internal("a vector lane past the vector's width"));
                }
                Ok(Item::One(self.load(
                    &name,
                    cell,
                    expr::lit_u32(u32::from(*lane)),
                )))
            }
            (
                ParamInfo::Tensor {
                    name,
                    cell,
                    count,
                    shape,
                },
                [],
            ) => {
                let index = self.read_index(&name, count, shape.as_deref())?;
                if self.domain.literal_count() == Some(count)
                    && !self.projection.outs.iter().any(|out| out.name == name)
                    && matches!(cell.scalar, ScalarType::F32 | ScalarType::I32)
                    && let ElementwiseGroup::Wide { base, lane, .. } = &self.group
                    && let (base, lane) = (base.clone(), *lane)
                {
                    let cached = self.group.cached(&name).cloned();
                    let vector = if let Some(vector) = cached {
                        vector
                    } else {
                        let vector = self.bind(expr::load_wide(
                            Place::Buffer {
                                param: name.clone(),
                                index: Box::new(base),
                            },
                            AccessWidth::W4,
                            AlignFact::Bytes(16),
                        ));
                        self.group.remember_wide(name.clone(), vector.clone());
                        vector
                    };
                    let value = V {
                        expr: widen(expr::extract(vector, lane), cell.scalar, cell.carrier),
                        carrier: cell.carrier,
                    };
                    return Ok(Item::One(self.bind_v(value)));
                }
                Ok(Item::One(self.load(&name, cell, index)))
            }
            (
                ParamInfo::Tensor {
                    name, cell, count, ..
                },
                [
                    MirProjection::Index(MirOperand::Constant(constant))
                    | MirProjection::ProvenIndex(MirOperand::Constant(constant)),
                ],
            ) => {
                let at = match constant {
                    MirConstant::Int(value) => u64::try_from(*value).ok(),
                    MirConstant::UInt(value) => Some(*value),
                    _ => None,
                };
                let Some(at) = at.filter(|at| *at < count) else {
                    return Err(internal("a constant index outside its tensor"));
                };
                // target: device tensor indices are 32-bit
                let at = u32::try_from(at).map_err(|_| impossible("a tensor index above 2^32"))?;
                Ok(Item::One(self.load(&name, cell, expr::lit_u32(at))))
            }
            _ => Err(not_yet("a projection of a kernel parameter")),
        }
    }

    /// The index at which an operand is read for this lane: its own position,
    /// zero for a one-element tensor, or the language's broadcast index when
    /// it is smaller than the result. A row operand repeats as a block: the
    /// position modulo the count. A shape that is both a prefix and suffix is
    /// not guessed. A run-time operand can be read directly when its axes are
    /// the domain's, or by modulo its extent product when its axes are a strict
    /// trailing suffix.
    fn read_index(
        &self,
        name: &str,
        count: u64,
        shape: Option<&[Axis]>,
    ) -> Result<Expr, LowerError> {
        if count == 1 {
            return Ok(expr::lit_u32(0));
        }
        if count == RUNTIME_SHAPED_ELEMENT_COUNT {
            return match &self.domain {
                ResultDomain::Runtime { axes, .. } if shape == Some(axes.as_slice()) => {
                    Ok(self.state.lane.clone())
                }
                ResultDomain::Runtime { axes, .. } => {
                    let Some(shape) = shape else {
                        return Err(not_yet(
                            "a run-time broadcast that is not a trailing suffix",
                        ));
                    };
                    let prefix = axes.starts_with(shape);
                    let suffix = axes.ends_with(shape);
                    if shape.len() >= axes.len() || !suffix || prefix {
                        return Err(not_yet(
                            "a run-time broadcast that is not a trailing suffix",
                        ));
                    }
                    let mut divisor = None;
                    for (axis, _) in shape.iter().enumerate() {
                        // target: KIR tensor axes are a u8
                        let axis = u8::try_from(axis)
                            .map_err(|_| impossible("a tensor axis above 255"))?;
                        let extent = self.lane_cast(expr::extent_of(name, axis));
                        divisor = Some(match divisor {
                            Some(product) => expr::mul(product, extent),
                            None => extent,
                        });
                    }
                    let Some(divisor) = divisor else {
                        return Err(not_yet(
                            "a run-time broadcast that is not a trailing suffix",
                        ));
                    };
                    Ok(expr::rem(self.state.lane.clone(), divisor))
                }
                _ => Err(not_yet(
                    "a run-time broadcast that is not a trailing suffix",
                )),
            };
        }
        let ResultDomain::Literal {
            count: domain,
            dims: domain_dims,
        } = &self.domain
        else {
            return Err(not_yet(
                "a run-time broadcast that is not a trailing suffix",
            ));
        };
        if count == *domain {
            return Ok(self.state.lane.clone());
        }
        if count > *domain || !domain.is_multiple_of(count) {
            return Err(internal(format!(
                "an operand of {count} elements against a result of {domain}"
            )));
        }
        let lane_lit = |count: u64| -> Result<Expr, LowerError> {
            if self.lane_wide {
                Ok(expr::lit_u64(count))
            } else {
                // target: device tensor counts are 32-bit
                u32::try_from(count)
                    .map(expr::lit_u32)
                    .map_err(|_| impossible("a count above 2^32"))
            }
        };
        let dims = shape.and_then(literal_dims);
        let (prefix, suffix) = match (dims.as_deref(), domain_dims.as_deref()) {
            (Some(dims), Some(domain)) => (domain.starts_with(dims), domain.ends_with(dims)),
            _ => (false, true),
        };
        match (prefix, suffix) {
            (true, true) => Err(internal(format!(
                "an operand of {count} elements that is both a row and a block of a result of {domain}"
            ))),
            (true, false) => Ok(expr::div(
                self.state.lane.clone(),
                lane_lit(*domain / count)?,
            )),
            (false, _) => Ok(expr::rem(self.state.lane.clone(), lane_lit(count)?)),
        }
    }

    fn load(&mut self, name: &str, cell: Cell, index: Expr) -> V {
        self.group.remember_scalar(name.to_owned());
        // This access has only element alignment; the group proof is not in
        // scope for projected, shifted, broadcast or otherwise scalar reads.
        let load = expr::load(Place::Buffer {
            param: name.to_owned(),
            index: Box::new(index),
        });
        let v = V {
            expr: widen(load, cell.scalar, cell.carrier),
            carrier: cell.carrier,
        };
        let v = self.bind_v(v);
        // A trapping float cell holds only finite values: its store checked.
        // The bound variable carries the fact to a lifted extremum.
        if cell.policy == StorePolicy::Trapping
            && cell.carrier.is_float()
            && let Expr::Var(var) = v.expr
        {
            self.finite_vars.insert(var);
        }
        v
    }

    /// The element type of the stage's lane position: `u64` for the
    /// elementwise stage, the 32-bit index type for a reduction stage's.
    fn lane_scalar(&self) -> ScalarType {
        if self.lane_wide {
            ScalarType::U64
        } else {
            ScalarType::U32
        }
    }

    /// `expr` in the lane position's type.
    fn lane_cast(&self, expr: Expr) -> Expr {
        expr::convert(expr, self.lane_scalar())
    }

    /// A lane-typed word.
    fn lane_word(&self, value: u64) -> Expr {
        if self.lane_wide {
            expr::lit_u64(value)
        } else {
            // target: device tensor extents are 32-bit
            expr::lit_u32(u32::try_from(value).unwrap_or(u32::MAX))
        }
    }

    /// Load one lane's element of a validated whole-tensor shift view by
    /// decomposing the base tensor's lane index into per-axis coordinates,
    /// applying the `clamp` or `wrap` offset on each axis, and reading the
    /// base buffer at the recombined flat index.
    fn shift_view_read(&mut self, view: &WholeTensorShiftView) -> Result<Item, LowerError> {
        let Some(ParamInfo::Tensor {
            name,
            cell,
            count,
            shape,
        }) = self.projection.infos.get(&view.base).cloned()
        else {
            return Err(internal(
                "a shift view whose base is not a tensor parameter",
            ));
        };
        let Some(shape) = shape else {
            return Err(internal("a shift view whose base tensor has no shape"));
        };
        let rank = view.offsets.len();
        if rank == 0 || shape.len() != rank {
            return Err(internal(
                "a shift view whose offsets disagree with its base rank",
            ));
        }
        if shape.contains(&Axis::Literal(0)) {
            // Only elide coordinate arithmetic when the launch itself is empty.
            // The load is unreachable, but supplies the correctly typed lane value.
            let empty_domain = match &self.domain {
                ResultDomain::Literal { count, .. } => *count == 0,
                ResultDomain::Runtime { axes, .. } => axes.contains(&Axis::Literal(0)),
            };
            if !empty_domain {
                return Err(internal("a shift view over a zero-extent axis"));
            }
            // Preserve the ordinary broadcast checks even when no lane reads.
            self.read_index(&name, count, Some(&shape))?;
            for dim in &shape {
                if let Axis::Literal(size) = dim {
                    u32::try_from(*size)
                        .map_err(|_| impossible("a shift view extent above 2^32"))?;
                }
            }
            return Ok(Item::One(self.load(&name, cell, expr::lit_u32(0))));
        }
        let (coords, extents) = if let Some(cached) = self.shift_coords.get(&view.base) {
            cached.clone()
        } else {
            let flat_in = self.read_index(&name, count, Some(&shape))?;
            let mut extents = Vec::with_capacity(rank);
            for (axis, dim) in shape.iter().enumerate() {
                let extent = match dim {
                    Axis::Literal(size) => {
                        let size = if self.lane_wide {
                            *size
                        } else {
                            // target: device tensor extents are 32-bit
                            u32::try_from(*size)
                                .map_err(|_| impossible("a shift view extent above 2^32"))?
                                .into()
                        };
                        self.lane_word(size)
                    }
                    Axis::Symbol(_) => {
                        // target: KIR tensor axes are a u8
                        let axis = u8::try_from(axis)
                            .map_err(|_| impossible("a tensor axis above 255"))?;
                        self.bind(self.lane_cast(expr::extent_of(&name, axis)))
                    }
                };
                extents.push(extent);
            }
            let mut coords = vec![self.lane_word(0); rank];
            let mut rest = self.bind(self.lane_cast(flat_in));
            for axis in (1..rank).rev() {
                coords[axis] = self.bind(expr::rem(rest.clone(), extents[axis].clone()));
                rest = self.bind(expr::div(rest, extents[axis].clone()));
            }
            coords[0] = rest;
            self.shift_coords
                .insert(view.base, (coords.clone(), extents.clone()));
            (coords, extents)
        };
        let mut flat: Option<Expr> = None;
        for axis in 0..rank {
            let moved = self.moved_shift_coordinate(
                view.edge,
                coords[axis].clone(),
                &extents[axis],
                view.offsets[axis],
            );
            flat = Some(match flat {
                None => moved,
                Some(prefix) => {
                    let scaled = expr::mul(prefix, extents[axis].clone());
                    self.bind(expr::add(scaled, moved))
                }
            });
        }
        let Some(shifted_flat) = flat else {
            return Err(internal("a shift view of rank zero"));
        };
        Ok(Item::One(self.load(&name, cell, shifted_flat)))
    }

    /// Lower a verified static `TensorExpand` inside a pointwise `Elementwise`
    /// kernel with proven mutable-output delivery by projecting `self.state.lane`
    /// onto the immutable `f32` source parameter via `expansion.index_terms()`
    /// and reading directly with scalar `self.load` (never materializing a
    /// repeated buffer, never issuing wide W4 reads on stretched axes, and never
    /// reading values from the shape-witness operand).
    fn tensor_expand(&mut self, call: &radix_mir::MirRuntimeCall) -> Result<V, LowerError> {
        if !self.is_elementwise
            || self.axis.is_some()
            || self.class_copy.is_some()
            || !matches!(self.state.window.top(), ReadWindow::Whole)
        {
            return Err(not_yet(
                "a tensor expansion outside a pointwise elementwise kernel",
            ));
        }
        if self.projection.outs.is_empty()
            || self
                .projection
                .outs
                .iter()
                .any(|out| !out.parameter || out.local.is_none())
        {
            return Err(not_yet(
                "a tensor expansion without a mutable output tensor parameter",
            ));
        }
        let expansion = radix_mir::tensor_expansion::TensorExpansion::for_call(
            self.kernel.function,
            call,
            self.kernel.context,
        )
        .ok_or_else(|| {
            not_yet("a tensor expansion without an exact compatible static tensor witness")
        })?;
        let Some(MirOperand::Place(source_place)) = call.args.first() else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        if !source_place.projections.is_empty() {
            return Err(not_yet("a tensor expansion over a projected tensor"));
        }
        let MirPlaceBase::Local(source_local) = source_place.base else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        if self.state.slots.contains_key(&Key::Local(source_local.0))
            || self
                .kernel
                .function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    radix_mir::read_analysis::statement_destination_place(statement)
                        .is_some_and(|dest| dest.base == MirPlaceBase::Local(source_local))
                })
        {
            return Err(not_yet(
                "a tensor expansion over a written or aliased tensor source",
            ));
        }
        let Some(ParamInfo::Tensor {
            name, cell, shape, ..
        }) = self.projection.infos.get(&source_local).cloned()
        else {
            return Err(not_yet(
                "a tensor expansion over a value that is not a tensor parameter",
            ));
        };
        if self
            .projection
            .outs
            .iter()
            .any(|out| out.local == Some(source_local) || out.name == name)
            || self.kernel.function.params.iter().any(|param| {
                param.local == source_local && param.mode == radix_mir::MirParamMode::MutRef
            })
        {
            return Err(not_yet(
                "a tensor expansion over a writable tensor parameter",
            ));
        }
        if cell.scalar != ScalarType::F32 || cell.carrier != Carrier::F32 {
            return Err(not_yet("a tensor expansion over elements that are not f32"));
        }
        let types = self.kernel.context.types.as_table();
        let Some(result_elem) = tensor_element(self.kernel.context, call.return_ty) else {
            return Err(internal("a tensor expansion whose result is not a tensor"));
        };
        let result_cell = super::types::cell(types, result_elem)?;
        if result_cell.scalar != ScalarType::F32 || result_cell.carrier != Carrier::F32 {
            return Err(not_yet("a tensor expansion over elements that are not f32"));
        }
        let Some(source_axes) = shape.as_deref().and_then(literal_dims) else {
            return Err(not_yet(
                "a tensor expansion over a run-time shaped source tensor",
            ));
        };
        if source_axes != expansion.source_shape {
            return Err(internal(
                "a tensor expansion whose source parameter disagrees with its expansion shape",
            ));
        }
        let ResultDomain::Literal {
            count: domain_count,
            dims: Some(domain_dims),
        } = &self.domain
        else {
            return Err(not_yet(
                "a tensor expansion in a run-time or unshaped result domain",
            ));
        };
        let result_count = expansion
            .result_shape
            .iter()
            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(|| impossible("a tensor expansion of more than 2^64 elements"))?;
        if result_count != *domain_count || expansion.result_shape != *domain_dims {
            return Err(not_yet(
                "a tensor expansion whose result shape disagrees with the kernel output shape",
            ));
        }
        if self.projection.outs.iter().any(|out| {
            out.shape.as_deref().and_then(literal_dims).as_deref()
                != Some(expansion.result_shape.as_slice())
        }) {
            return Err(not_yet(
                "a tensor expansion whose result shape disagrees with a mutable output shape",
            ));
        }
        let mut src_index: Option<Expr> = None;
        for (_target_axis, target_stride, target_extent, source_stride) in expansion.index_terms() {
            let coord = if target_stride == 1 {
                self.state.lane.clone()
            } else {
                self.bind(expr::div(
                    self.state.lane.clone(),
                    self.lane_word(target_stride),
                ))
            };
            let wrapped = self.bind(expr::rem(coord, self.lane_word(target_extent)));
            let term = if source_stride == 1 {
                wrapped
            } else {
                self.bind(expr::mul(wrapped, self.lane_word(source_stride)))
            };
            src_index = Some(match src_index {
                None => term,
                Some(acc) => self.bind(expr::add(acc, term)),
            });
        }
        let src_index = src_index.unwrap_or_else(|| self.lane_word(0));
        Ok(self.load(&name, cell, src_index))
    }

    /// Coordinate `c` (`0 <= c < extent`, `extent >= 1`) moved by `offset`
    /// under `clamp` or `wrap`. Every intermediate subtraction satisfies
    /// `lhs >= rhs` and every sum fits in `u32` unconditionally so eager
    /// `select` evaluation never overflows or underflows on any lane.
    fn moved_shift_coordinate(
        &mut self,
        edge: ShiftViewEdge,
        coordinate: Expr,
        extent: &Expr,
        offset: i64,
    ) -> Expr {
        if offset == 0 {
            return coordinate;
        }
        // A clamp offset keeps its full magnitude up to the u32 extent range:
        // the shapes below saturate against the extent (`min` with the room,
        // `max(c, mag) - mag`), so a magnitude clamped at `u32::MAX` still
        // lands on the same element when the true offset is larger.
        let mag = u64::try_from(offset.unsigned_abs()).unwrap_or(u64::MAX);
        let mag = self.lane_word(mag);
        match edge {
            ShiftViewEdge::Clamp if offset > 0 => {
                // `min(c + mag, extent - 1)` = `c + min(mag, (extent - 1) - c)`.
                let last = self.bind(self.lane_cast(expr::sub(extent.clone(), self.lane_word(1))));
                let room = self.bind(self.lane_cast(expr::sub(last, coordinate.clone())));
                let step = self.bind(expr::select(expr::lt(mag.clone(), room.clone()), mag, room));
                self.bind(self.lane_cast(expr::add(coordinate, step)))
            }
            ShiftViewEdge::Clamp => {
                // `max(c, mag) - mag`: `floor >= mag` unconditionally.
                let floor = self.bind(expr::select(
                    expr::ge(coordinate.clone(), mag.clone()),
                    coordinate,
                    mag.clone(),
                ));
                self.bind(self.lane_cast(expr::sub(floor, mag)))
            }
            ShiftViewEdge::Wrap if offset > 0 => {
                // `(c + (mag % extent)) % extent` without overflow, underflow,
                // or a second modulo.
                let step = self.bind(expr::rem(mag, extent.clone()));
                let room = self.bind(self.lane_cast(expr::sub(extent.clone(), coordinate.clone())));
                let fits = self.bind(expr::lt(step.clone(), room.clone()));
                let safe_step =
                    self.bind(expr::select(fits.clone(), step.clone(), self.lane_word(0)));
                let plus = self.bind(self.lane_cast(expr::add(coordinate, safe_step)));
                let high_step = self.bind(expr::select(fits.clone(), room.clone(), step));
                let wrapped = self.bind(self.lane_cast(expr::sub(high_step, room)));
                self.bind(expr::select(fits, plus, wrapped))
            }
            ShiftViewEdge::Wrap => {
                // `(c - (mag % extent)) mod extent` without overflow, underflow,
                // or a second modulo.
                let step = self.bind(expr::rem(mag, extent.clone()));
                let ge_step = self.bind(expr::ge(coordinate.clone(), step.clone()));
                let floor = self.bind(expr::select(
                    ge_step.clone(),
                    coordinate.clone(),
                    step.clone(),
                ));
                let minus = self.bind(self.lane_cast(expr::sub(floor, step.clone())));
                let tail = self.bind(self.lane_cast(expr::sub(extent.clone(), step)));
                let safe_c =
                    self.bind(expr::select(ge_step.clone(), self.lane_word(0), coordinate));
                let wrapped = self.bind(self.lane_cast(expr::add(safe_c, tail)));
                self.bind(expr::select(ge_step, minus, wrapped))
            }
        }
    }

    // ---- operations ---------------------------------------------------------------

    /// Give a constant its type: `hint`, else the carrier of `like`.
    fn settle(&self, arg: Arg, like: Option<Carrier>) -> Result<V, LowerError> {
        match arg {
            Arg::Val(v) => Ok(v),
            Arg::Bool(value) => Ok(V {
                expr: expr::lit_bool(value),
                carrier: Carrier::Bool,
            }),
            Arg::Float(value) => match like {
                Some(Carrier::F32) => Ok(V {
                    expr: expr::lit_f32(value as f32),
                    carrier: Carrier::F32,
                }),
                Some(Carrier::F64) => Ok(V {
                    expr: expr::lit_f64(value),
                    carrier: Carrier::F64,
                }),
                _ => Err(internal("a float constant with no float type to take")),
            },
            Arg::Int(value) => match like {
                Some(Carrier::Int) => Ok(V {
                    expr: expr::lit_int(ScalarType::I64, value),
                    carrier: Carrier::Int,
                }),
                Some(Carrier::UInt) => Ok(V {
                    expr: expr::lit_int(ScalarType::U64, value),
                    carrier: Carrier::UInt,
                }),
                Some(Carrier::F32) => Ok(V {
                    expr: expr::lit_f32(value as f32),
                    carrier: Carrier::F32,
                }),
                Some(Carrier::F64) => Ok(V {
                    expr: expr::lit_f64(value as f64),
                    carrier: Carrier::F64,
                }),
                _ => Err(internal("an integer constant with no number type to take")),
            },
        }
    }

    fn settle_one(&self, arg: Arg, hint: Option<Carrier>) -> Result<V, LowerError> {
        self.settle(arg, hint)
    }

    /// Two operands of one type: a constant takes the other's type.
    fn pair(
        &mut self,
        lhs: &MirOperand,
        rhs: &MirOperand,
        hint: Option<Carrier>,
    ) -> Result<(V, V), LowerError> {
        let a = self.arg(lhs)?;
        let b = self.arg(rhs)?;
        let like = match (&a, &b) {
            (Arg::Val(v), _) | (_, Arg::Val(v)) => Some(v.carrier),
            _ => hint,
        };
        let a = self.settle(a, like)?;
        let b = self.settle(b, like)?;
        if a.carrier != b.carrier {
            return Err(internal(format!(
                "operands of {:?} and {:?}",
                a.carrier, b.carrier
            )));
        }
        self.check_operand(a.carrier)?;
        Ok((a, b))
    }

    /// A carrier an operand of a lift may have: the arithmetic carriers, or a
    /// flag (compared, joined or selected, never added).
    fn check_operand(&self, carrier: Carrier) -> Result<(), LowerError> {
        match carrier {
            Carrier::Bool => Ok(()),
            other => self.check_carrier(other),
        }
    }

    fn check_carrier(&self, carrier: Carrier) -> Result<(), LowerError> {
        match carrier {
            Carrier::F32 | Carrier::Int | Carrier::UInt => Ok(()),
            Carrier::F64 if self.float64 => Ok(()),
            // target: this device has no binary64
            Carrier::F64 => Err(impossible("an f64 value on a target without binary64")),
            other => Err(not_yet(format!("a {other:?} value in a tensor expression"))),
        }
    }

    /// One lane's integer or float operation. An operation of a modular word (`wrapping`)
    /// reduces at its width, as the lane body does, so its exact sum, difference, product or
    /// left shift is a ring operation and not a fault; every other integer operation is exact.
    fn binary(&self, op: MirBinOp, a: V, b: V, ty: Option<MirType>) -> Result<V, LowerError> {
        self.check_carrier(a.carrier)?;
        let arith = |op: ArithOp| V {
            expr: Expr::arith(op, a.expr.clone(), b.expr.clone()),
            carrier: a.carrier,
        };
        let modular =
            ty.is_some_and(|ty| modular_width(self.kernel.context.types.as_table(), ty).is_some());
        let ring = |op: ArithOp| {
            if !modular {
                return op;
            }
            match op {
                ArithOp::Add => ArithOp::WrapAdd,
                ArithOp::Sub => ArithOp::WrapSub,
                ArithOp::Mul => ArithOp::WrapMul,
                ArithOp::Shl => ArithOp::WrapShl,
                other => other,
            }
        };
        match op {
            MirBinOp::Add => Ok(arith(ring(ArithOp::Add))),
            MirBinOp::Sub => Ok(arith(ring(ArithOp::Sub))),
            MirBinOp::Mul => Ok(arith(ring(ArithOp::Mul))),
            MirBinOp::Div if a.carrier.is_float() => Ok(arith(ArithOp::Div)),
            MirBinOp::Div => Err(not_yet("integer division in a tensor expression")),
            MirBinOp::BitAnd if a.carrier.is_int() => Ok(arith(ArithOp::BitAnd)),
            MirBinOp::BitOr if a.carrier.is_int() => Ok(arith(ArithOp::BitOr)),
            MirBinOp::BitXor if a.carrier.is_int() => Ok(arith(ArithOp::BitXor)),
            MirBinOp::Shl if a.carrier.is_int() => Ok(arith(ring(ArithOp::Shl))),
            MirBinOp::Shr if a.carrier.is_int() => Ok(arith(ArithOp::Shr)),
            other => Err(not_yet(format!(
                "the operator {other:?} in a tensor expression"
            ))),
        }
    }

    fn unary(&self, op: MirUnOp, v: V) -> Result<V, LowerError> {
        self.check_carrier(v.carrier)?;
        let float = v.carrier.is_float();
        let zero = || V {
            expr: match v.carrier {
                Carrier::F64 => expr::lit_f64(0.0),
                _ => expr::lit_f32(0.0),
            },
            carrier: v.carrier,
        };
        let math = |func: MathFn, v: &V| V {
            expr: Expr::math(func, vec![v.expr.clone()]),
            carrier: v.carrier,
        };
        match op {
            MirUnOp::Neg => Ok(V {
                expr: Expr::Unary(UnaryOp::Neg, Box::new(v.expr)),
                carrier: v.carrier,
            }),
            MirUnOp::Tanh if float => Ok(math(MathFn::Tanh, &v)),
            MirUnOp::Exp if float => Ok(math(MathFn::Exp, &v)),
            MirUnOp::Sqrt if float => Ok(math(MathFn::Sqrt, &v)),
            MirUnOp::Relu if float => {
                let positive = Expr::compare(CompareOp::Gt, v.expr.clone(), zero().expr);
                Ok(V {
                    expr: expr::select(positive, v.expr, zero().expr),
                    carrier: v.carrier,
                })
            }
            MirUnOp::Gelu if float => Ok(self.gelu(&v)),
            other => Err(not_yet(format!(
                "the unary {other:?} in a tensor expression"
            ))),
        }
    }

    /// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    fn gelu(&self, x: &V) -> V {
        let constant = |value: f64| match x.carrier {
            Carrier::F64 => expr::lit_f64(value),
            _ => expr::lit_f32(value as f32),
        };
        let cubed = expr::mul(expr::mul(x.expr.clone(), x.expr.clone()), x.expr.clone());
        let inner = expr::mul(
            constant(0.797_884_560_802_865_4),
            expr::add(x.expr.clone(), expr::mul(constant(0.044_715), cubed)),
        );
        let tanh = Expr::math(MathFn::Tanh, vec![inner]);
        V {
            expr: expr::mul(
                expr::mul(constant(0.5), x.expr.clone()),
                expr::add(constant(1.0), tanh),
            ),
            carrier: x.carrier,
        }
    }

    fn runtime_call(&mut self, call: &radix_mir::MirRuntimeCall) -> Result<Item, LowerError> {
        let hint = self.value_carrier(call.return_ty);
        let args = &call.args;
        let one = |this: &mut Self, operand: &MirOperand| -> Result<V, LowerError> {
            let arg = this.arg(operand)?;
            this.settle(arg, hint)
        };
        let out = match call.intrinsic {
            MirIntrinsic::Convert(ref conversion)
                if conversion.flavor == MirConversionFlavor::Shaped =>
            {
                self.shaped_cast(conversion, single(args)?)?
            }
            MirIntrinsic::Convert(ref conversion) => self.converted(conversion, args, hint)?,
            MirIntrinsic::Collection(op) => match op {
                MirCollectionOp::TensorAdd => self.lifted(MirBinOp::Add, args, hint)?,
                MirCollectionOp::TensorSub => self.lifted(MirBinOp::Sub, args, hint)?,
                MirCollectionOp::TensorMul => self.lifted(MirBinOp::Mul, args, hint)?,
                MirCollectionOp::TensorDiv => self.lifted(MirBinOp::Div, args, hint)?,
                MirCollectionOp::TensorNeg => {
                    let v = one(self, single(args)?)?;
                    self.unary(MirUnOp::Neg, v)?
                }
                MirCollectionOp::TensorRelu => {
                    let v = one(self, single(args)?)?;
                    self.unary(MirUnOp::Relu, v)?
                }
                MirCollectionOp::TensorGelu => {
                    let v = one(self, single(args)?)?;
                    self.unary(MirUnOp::Gelu, v)?
                }
                // The shape operand is read for its shape only.
                MirCollectionOp::TensorFill => {
                    let [_, value] = args.as_slice() else {
                        return Err(internal("a fill without a shape and a value"));
                    };
                    one(self, value)?
                }
                MirCollectionOp::TensorExpand => self.tensor_expand(call)?,
                MirCollectionOp::TensorSumAxis => self.reduced_value(args)?,
                MirCollectionOp::SinCos => return self.scalar_sincos(call),
                MirCollectionOp::ScalarMath(MirMathFunction::Sqrt) => {
                    let v = one(self, single(args)?)?;
                    self.check_carrier(v.carrier)?;
                    if !v.carrier.is_float() {
                        return Err(not_yet("scalar sqrt over a non-float element"));
                    }
                    V {
                        expr: expr::math1(MathFn::Sqrt, v.expr),
                        carrier: v.carrier,
                    }
                }
                MirCollectionOp::TensorMath(function) => {
                    let v = one(self, single(args)?)?;
                    self.check_carrier(v.carrier)?;
                    if !v.carrier.is_float() {
                        return Err(not_yet("tensor math over a non-float element"));
                    }
                    let expr = match function {
                        MirMathFunction::Sign => {
                            let (bits_ty, float_ty, sign, one_bits) = match v.carrier {
                                Carrier::F32 => {
                                    (ScalarType::U32, ScalarType::F32, 0x8000_0000, 0x3f80_0000)
                                }
                                Carrier::F64 => (
                                    ScalarType::U64,
                                    ScalarType::F64,
                                    0x8000_0000_0000_0000,
                                    0x3ff0_0000_0000_0000,
                                ),
                                _ => return Err(not_yet("tensor sign over a non-float element")),
                            };
                            let bits = expr::bitcast(v.expr.clone(), bits_ty);
                            let signed_one = expr::bitcast(
                                expr::bit_or(
                                    expr::bit_and(bits, expr::lit_int(bits_ty, sign)),
                                    expr::lit_int(bits_ty, one_bits),
                                ),
                                float_ty,
                            );
                            expr::select(
                                expr::eq(v.expr.clone(), v.expr.clone()),
                                signed_one,
                                v.expr,
                            )
                        }
                        MirMathFunction::Round => {
                            let (bits_ty, float_ty, sign_mask) = match v.carrier {
                                Carrier::F32 => (ScalarType::U32, ScalarType::F32, 0x8000_0000),
                                Carrier::F64 => {
                                    (ScalarType::U64, ScalarType::F64, 0x8000_0000_0000_0000)
                                }
                                _ => return Err(not_yet("tensor round over a non-float element")),
                            };
                            let flit = |value: f64| {
                                Expr::Const(Constant::Float {
                                    ty: float_ty,
                                    value,
                                })
                            };
                            let x = self.bind(v.expr);
                            let f = self.bind(expr::math1(MathFn::Floor, x.clone()));
                            let frac = self.bind(expr::sub(x.clone(), f.clone()));
                            let up = expr::add(f.clone(), flit(1.0));
                            let half_f =
                                expr::math1(MathFn::Floor, expr::mul(f.clone(), flit(0.5)));
                            let is_even = expr::eq(
                                expr::sub(f.clone(), expr::mul(flit(2.0), half_f)),
                                flit(0.0),
                            );
                            let tie = expr::select(is_even, f.clone(), up.clone());
                            let rounded = self.bind(expr::select(
                                expr::lt(frac.clone(), flit(0.5)),
                                f,
                                expr::select(
                                    expr::gt(frac.clone(), flit(0.5)),
                                    up,
                                    expr::select(expr::eq(frac, flit(0.5)), tie, x.clone()),
                                ),
                            ));
                            // IEEE-754 roundToIntegralTiesToEven preserves the sign of
                            // negative zero when values in [-0.5, -0.0] round to zero
                            // (`floor + 1.0` would otherwise produce `+0.0`).
                            let signed_zero = expr::bitcast(
                                expr::bit_and(
                                    expr::bitcast(x, bits_ty),
                                    expr::lit_int(bits_ty, sign_mask),
                                ),
                                float_ty,
                            );
                            expr::select(expr::eq(rounded.clone(), flit(0.0)), signed_zero, rounded)
                        }
                        MirMathFunction::Sqrt => Expr::math(MathFn::Sqrt, vec![v.expr]),
                        MirMathFunction::Tanh => Expr::math(MathFn::Tanh, vec![v.expr]),
                        MirMathFunction::Rsqrt => Expr::math(MathFn::Rsqrt, vec![v.expr]),
                        MirMathFunction::Exp => Expr::math(MathFn::Exp, vec![v.expr]),
                        MirMathFunction::Sin => Expr::math(MathFn::Sin, vec![v.expr]),
                        MirMathFunction::Cos => Expr::math(MathFn::Cos, vec![v.expr]),
                        MirMathFunction::Exp2 => Expr::math(MathFn::Exp2, vec![v.expr]),
                        MirMathFunction::Log2 => Expr::math(MathFn::Log2, vec![v.expr]),
                        MirMathFunction::Floor => Expr::math(MathFn::Floor, vec![v.expr]),
                        MirMathFunction::Ceiling => Expr::math(MathFn::Ceil, vec![v.expr]),
                        MirMathFunction::Truncate => Expr::math(MathFn::Trunc, vec![v.expr]),
                        // The refusal names the operation as the source
                        // spells it (`expm1`), not the Rust variant: it is
                        // the reason a device run refuses, so the name must
                        // survive to the source-facing diagnostic unchanged.
                        other => {
                            return Err(not_yet(format!(
                                "the tensor math function `{}`",
                                other.name()
                            )));
                        }
                    };
                    V {
                        expr,
                        carrier: v.carrier,
                    }
                }
                MirCollectionOp::TensorMath2(function) => {
                    let [y, x] = args.as_slice() else {
                        return Err(internal("a binary tensor math call without two operands"));
                    };
                    let y = one(self, y)?;
                    let x = one(self, x)?;
                    self.check_carrier(y.carrier)?;
                    self.check_carrier(x.carrier)?;
                    if !(y.carrier.is_float() && x.carrier.is_float()) {
                        return Err(not_yet("tensor math over a non-float element"));
                    }
                    let func = match function {
                        MirBinaryMathFunction::Atan2 => MathFn::Atan2,
                        MirBinaryMathFunction::Hypot => MathFn::Hypot,
                    };
                    V {
                        expr: Expr::math(func, vec![y.expr, x.expr]),
                        carrier: y.carrier,
                    }
                }
                MirCollectionOp::TensorLdexp => {
                    let [x_arg, k_arg] = args.as_slice() else {
                        return Err(internal("a tensor ldexp call without two operands"));
                    };
                    let x = one(self, x_arg)?;
                    let k = one(self, k_arg)?;
                    self.check_carrier(x.carrier)?;
                    self.check_carrier(k.carrier)?;
                    if !x.carrier.is_float() {
                        return Err(not_yet("tensor ldexp over a non-float element"));
                    }
                    if !matches!(k.carrier, Carrier::Int | Carrier::UInt) {
                        return Err(not_yet("tensor ldexp with a non-integer exponent"));
                    }
                    V {
                        expr: Expr::math(MathFn::Ldexp, vec![x.expr, k.expr]),
                        carrier: x.carrier,
                    }
                }
                MirCollectionOp::TensorFma => {
                    let [a_arg, b_arg, c_arg] = args.as_slice() else {
                        return Err(internal("a tensor fma call without three operands"));
                    };
                    let types = self.kernel.context.types.as_table();
                    let element_ty = tensor_element(self.kernel.context, call.return_ty)
                        .unwrap_or(call.return_ty);
                    let half = super::types::half_float_format(types, element_ty)
                        == Some(radix_kir::ir::FloatBits::Half);
                    let Some(fma_carrier) =
                        native_fma_carrier(types, element_ty).or(half.then_some(Carrier::F32))
                    else {
                        return Err(not_yet("tensor fma in a narrow float format"));
                    };
                    let a = one(self, a_arg)?;
                    let b = one(self, b_arg)?;
                    let c = one(self, c_arg)?;
                    self.check_carrier(fma_carrier)?;
                    self.check_carrier(a.carrier)?;
                    self.check_carrier(b.carrier)?;
                    self.check_carrier(c.carrier)?;
                    if !(a.carrier.is_float() && b.carrier.is_float() && c.carrier.is_float()) {
                        return Err(not_yet("tensor fma over a non-float element"));
                    }
                    let (a_expr, b_expr, c_expr) = match fma_carrier {
                        Carrier::F32
                            if a.carrier == Carrier::F32
                                && b.carrier == Carrier::F32
                                && c.carrier == Carrier::F32 =>
                        {
                            (a.expr, b.expr, c.expr)
                        }
                        Carrier::F32 => {
                            return Err(not_yet("tensor fma with mixed float widths"));
                        }
                        Carrier::F64 => {
                            let widen = |v: V| match v.carrier {
                                Carrier::F64 => v.expr,
                                _ => convert(v.expr, ScalarType::F64),
                            };
                            (widen(a), widen(b), widen(c))
                        }
                        _ => return Err(not_yet("tensor fma in a narrow float format")),
                    };
                    let fma = if half {
                        let narrow = |x| Box::new(convert(x, ScalarType::F16));
                        convert(
                            Expr::Fma(narrow(a_expr), narrow(b_expr), narrow(c_expr)),
                            ScalarType::F32,
                        )
                    } else {
                        Expr::Fma(Box::new(a_expr), Box::new(b_expr), Box::new(c_expr))
                    };
                    V {
                        expr: fma,
                        carrier: fma_carrier,
                    }
                }
                other => {
                    return Err(not_yet(format!("the collection operation {other:?}")));
                }
            },
            MirIntrinsic::TensorLift(op) => match op {
                MirLiftOp::Add => self.lifted(MirBinOp::Add, args, hint)?,
                MirLiftOp::Sub => self.lifted(MirBinOp::Sub, args, hint)?,
                MirLiftOp::Mul => self.lifted(MirBinOp::Mul, args, hint)?,
                MirLiftOp::Div | MirLiftOp::TrueDiv => self.lifted(MirBinOp::Div, args, hint)?,
                MirLiftOp::Neg => {
                    let v = one(self, single(args)?)?;
                    self.unary(MirUnOp::Neg, v)?
                }
                MirLiftOp::Mod => self.remainder_lift(args, hint)?,
                MirLiftOp::Max => self.extremum_lift(true, args, hint, call.return_ty)?,
                MirLiftOp::Min => self.extremum_lift(false, args, hint, call.return_ty)?,
                MirLiftOp::Lt => self.compared(CompareOp::Lt, args)?,
                MirLiftOp::Gt => self.compared(CompareOp::Gt, args)?,
                MirLiftOp::LtEq => self.compared(CompareOp::Le, args)?,
                MirLiftOp::GtEq => self.compared(CompareOp::Ge, args)?,
                MirLiftOp::Eq => self.compared(CompareOp::Eq, args)?,
                MirLiftOp::NotEq => self.compared(CompareOp::Ne, args)?,
                MirLiftOp::And => self.joined(ArithOp::And, args)?,
                MirLiftOp::Or => self.joined(ArithOp::Or, args)?,
                MirLiftOp::Not => {
                    let flag = self.flag(single(args)?)?;
                    V {
                        expr: Expr::Unary(UnaryOp::Not, Box::new(flag.expr)),
                        carrier: Carrier::Bool,
                    }
                }
                MirLiftOp::Select => self.selected(args, hint)?,
                MirLiftOp::Coalesce => {
                    // language: no element of a device tensor is nihil
                    return Err(impossible(
                        "a coalescing lift (no element of a device tensor is nihil)",
                    ));
                }
                other => return Err(not_yet(format!("the tensor lift {other:?}"))),
            },
            _ => {
                return Err(not_yet(format!(
                    "a runtime call other than a tensor operation ({:?})",
                    call.intrinsic
                )));
            }
        };
        Ok(Item::One(self.bind_v(out)))
    }

    fn scalar_sincos(&mut self, call: &radix_mir::MirRuntimeCall) -> Result<Item, LowerError> {
        let types = self.kernel.context.types.as_table();
        let member = types
            .binary_float_pair_member(call.return_ty.semantic_id())
            .map(MirType::semantic)
            .ok_or_else(|| internal("sincos pair type"))?;
        let carrier = carrier(types, member)?;
        let half = super::types::half_float_format(types, member);
        self.check_carrier(carrier)?;
        let x = self.arg(single(&call.args)?)?;
        let x = self.settle_one(x, Some(carrier))?;
        let pair = self.bind(expr::math1(MathFn::SinCos, x.expr));
        let mut members = Vec::with_capacity(2);
        for lane in [0, 1] {
            let mut value = expr::extract(pair.clone(), lane);
            if let Some(format) = half {
                value = expr::float_from_bits(expr::float_to_bits(value, format), format);
            }
            members.push(Item::One(self.bind_v(V {
                expr: value,
                carrier,
            })));
        }
        Ok(Item::Many(members))
    }

    /// The source slot already holds this lane's logical cell. Bind the converted
    /// value in the same lane program; only the result-store path owns buffers.
    fn shaped_cast(
        &mut self,
        conversion: &MirConversion,
        operand: &MirOperand,
    ) -> Result<V, LowerError> {
        use radix_types::shaped_conversion::{ShapedFamily, lane_float, parts, same_shape};
        let types = self.kernel.context.types.as_table();
        let source = parts(types, conversion.source_ty.semantic_id());
        let target = parts(types, conversion.target_ty.semantic_id());
        let (
            Some((ShapedFamily::Tensor, from, source_shape)),
            Some((ShapedFamily::Tensor, to, target_shape)),
        ) = (source, target)
        else {
            return Err(not_yet("a shaped cast outside a tensor lane program"));
        };
        if !same_shape(types, source_shape, target_shape) {
            return Err(internal("a shaped cast that changes tensor axes"));
        }
        if !conversion.params.is_empty()
            || conversion.recovery.is_some()
            || !lane_float(types, from)
            || !lane_float(types, to)
        {
            return Err(not_yet(
                "a policy-bearing or non-float shaped cast in a tensor lane",
            ));
        }
        let from = MirType::semantic(from);
        let to = MirType::semantic(to);
        let source_carrier = carrier(types, from)?;
        let target_carrier = carrier(types, to)?;
        self.check_carrier(target_carrier)?;
        let value = self.arg(operand)?;
        let value = self.settle(value, Some(source_carrier))?;
        let mut expr = if source_carrier == target_carrier {
            value.expr
        } else {
            convert(value.expr, target_carrier.scalar())
        };
        if let Some(format) = super::types::half_float_format(types, to)
            && super::types::half_float_format(types, from) != Some(format)
        {
            expr = expr::float_from_bits(expr::float_to_bits(expr, format), format);
        }
        Ok(V {
            expr,
            carrier: target_carrier,
        })
    }

    /// One lane's value read as the conversion's target type. The guards are
    /// the lane body's: a cast or a run-time conversion between numbers, and a
    /// conversion whose value both types hold unchanged (a `wrapping` word read
    /// as its plain width, or the reverse) is the value itself. A width limit
    /// applies at the result store as it does for any other value, so an
    /// integer keeps its exact value here.
    fn converted(
        &mut self,
        conversion: &MirConversion,
        args: &[MirOperand],
        hint: Option<Carrier>,
    ) -> Result<V, LowerError> {
        if !matches!(
            conversion.flavor,
            MirConversionFlavor::Cast | MirConversionFlavor::Runtime
        ) {
            return Err(not_yet("a conversion of a proven narrowing"));
        }
        let [operand] = args else {
            return Err(internal("a conversion with other than one argument"));
        };
        let types = self.kernel.context.types.as_table();
        let source = carrier(types, conversion.source_ty).ok();
        let value = self.arg(operand)?;
        let value = self.settle(value, source.or(hint))?;
        let target = carrier(types, conversion.target_ty)?;
        if value.carrier == target {
            return Ok(value);
        }
        let expr = match (value.carrier, target) {
            (Carrier::Int | Carrier::UInt, Carrier::F64) => convert(value.expr, ScalarType::F64),
            (Carrier::Int | Carrier::UInt, Carrier::F32) => {
                convert(convert(value.expr, ScalarType::F64), ScalarType::F32)
            }
            (Carrier::Int | Carrier::UInt, Carrier::UInt | Carrier::Int) => convert_with(
                value.expr,
                target.scalar(),
                policy_of(types, conversion.target_ty),
            ),
            (Carrier::F32, Carrier::F64) => convert(value.expr, ScalarType::F64),
            (Carrier::F64, Carrier::F32) => convert(value.expr, ScalarType::F32),
            (from, to) => {
                return Err(not_yet(format!(
                    "a conversion from {from:?} to {to:?} in a tensor expression"
                )));
            }
        };
        self.check_carrier(target)?;
        Ok(V {
            expr,
            carrier: target,
        })
    }

    fn lifted(
        &mut self,
        op: MirBinOp,
        args: &[MirOperand],
        hint: Option<Carrier>,
    ) -> Result<V, LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("a binary tensor operation without two operands"));
        };
        let (a, b) = self.pair(lhs, rhs, hint)?;
        self.binary(op, a, b, None)
    }

    /// The extremum lift `⊔` or `⊓`, the language's scalar extremum per
    /// element. A float result is the IEEE-754 maximum or minimum: a NaN
    /// operand gives NaN, and `-0.0` orders below `0.0`. An integer result
    /// takes the second operand only when it beats the first strictly.
    fn extremum_lift(
        &mut self,
        greater: bool,
        args: &[MirOperand],
        hint: Option<Carrier>,
        result_ty: MirType,
    ) -> Result<V, LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("an extremum without two operands"));
        };
        let (a, b) = self.pair(lhs, rhs, hint)?;
        self.check_carrier(a.carrier)?;
        if a.carrier != b.carrier {
            return Err(internal("an extremum of operands of different types"));
        }
        let (a, b) = (self.bind_v(a), self.bind_v(b));
        let beats = if greater {
            CompareOp::Gt
        } else {
            CompareOp::Lt
        };
        if a.carrier.is_float() {
            let zero = match a.carrier {
                Carrier::F64 => expr::lit_f64(0.0),
                _ => expr::lit_f32(0.0),
            };
            let nan = |e: &Expr| expr::ne(e.clone(), e.clone());
            // A tie of zeros takes the sign the extremum wants: `a + b` keeps
            // `-0.0` only when both are, which is the maximum; the minimum is
            // its mirror.
            let zeros = if greater {
                expr::add(a.expr.clone(), b.expr.clone())
            } else {
                expr::neg(expr::add(
                    expr::neg(a.expr.clone()),
                    expr::neg(b.expr.clone()),
                ))
            };
            let tie = expr::select(expr::eq(a.expr.clone(), zero), zeros, a.expr.clone());
            let ordered = expr::select(
                Expr::compare(beats, b.expr.clone(), a.expr.clone()),
                b.expr.clone(),
                expr::select(
                    Expr::compare(beats, a.expr.clone(), b.expr.clone()),
                    a.expr.clone(),
                    tie,
                ),
            );
            let native = native_fma_carrier(
                self.kernel.context.types.as_table(),
                tensor_element(self.kernel.context, result_ty).unwrap_or(result_ty),
            )
            .is_some();
            // Both operands proven finite (each a variable a trapping float
            // cell load bound): the NaN selects have no work.
            if matches!((&a.expr, &b.expr), (Expr::Var(x), Expr::Var(y))
                if self.finite_vars.contains(x) && self.finite_vars.contains(y))
            {
                return Ok(V {
                    expr: if native {
                        Expr::math(MathFn::PointwiseExtremum, vec![ordered])
                    } else {
                        ordered
                    },
                    carrier: a.carrier,
                });
            }
            let numbers = expr::select(nan(&b.expr), b.expr.clone(), ordered);
            let expanded = expr::select(nan(&a.expr), a.expr, numbers);
            return Ok(V {
                expr: if native {
                    Expr::math(MathFn::PointwiseExtremum, vec![expanded])
                } else {
                    expanded
                },
                carrier: a.carrier,
            });
        }
        Ok(V {
            expr: expr::select(
                Expr::compare(beats, b.expr.clone(), a.expr.clone()),
                b.expr,
                a.expr,
            ),
            carrier: a.carrier,
        })
    }

    /// The remainder lift `%`, taking the divisor's sign (floored), as the
    /// host does. A float remainder is the `fmod` shifted by the divisor once
    /// where it lies across zero from it, and a zero takes the divisor's sign.
    /// An integer remainder faults on a zero divisor, which a tensor
    /// expression cannot report, so it is taken only where the divisor is
    /// proven nonzero.
    fn remainder_lift(
        &mut self,
        args: &[MirOperand],
        hint: Option<Carrier>,
    ) -> Result<V, LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("a remainder without two operands"));
        };
        let (a, b) = self.pair(lhs, rhs, hint)?;
        self.check_carrier(a.carrier)?;
        if a.carrier != b.carrier {
            return Err(internal("a remainder of operands of different types"));
        }
        if !a.carrier.is_float() {
            if !Facts::standalone().proven_nonzero(&b.expr) {
                return Err(not_yet(
                    "an integer remainder by a divisor not proven nonzero in a tensor expression",
                ));
            }
            return Ok(V {
                expr: Expr::arith(ArithOp::Rem, a.expr, b.expr),
                carrier: a.carrier,
            });
        }
        let (a, b) = (self.bind_v(a), self.bind_v(b));
        let (zero, negative_zero) = match a.carrier {
            Carrier::F64 => (expr::lit_f64(0.0), expr::lit_f64(-0.0)),
            _ => (expr::lit_f32(0.0), expr::lit_f32(-0.0)),
        };
        let rest = self.bind(Expr::Math {
            func: MathFn::Fmod,
            args: vec![a.expr, b.expr.clone()],
        });
        // A zero remainder implies a finite nonzero divisor, so its sign is
        // `b < 0`.
        let signed_zero = expr::select(
            expr::lt(b.expr.clone(), zero.clone()),
            negative_zero,
            zero.clone(),
        );
        let differ = expr::ne(
            expr::lt(rest.clone(), zero.clone()),
            expr::lt(b.expr.clone(), zero.clone()),
        );
        let shifted = expr::add(rest.clone(), b.expr);
        let adjusted = expr::select(differ, shifted, rest.clone());
        Ok(V {
            expr: expr::select(expr::eq(rest, zero), signed_zero, adjusted),
            carrier: a.carrier,
        })
    }

    /// A comparison lift: one flag per element, the comparison of the two
    /// operands' elements (a float comparison is IEEE: a NaN is unordered, so
    /// every comparison but `≉` is false).
    fn compared(&mut self, op: CompareOp, args: &[MirOperand]) -> Result<V, LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("a comparison without two operands"));
        };
        // The result is a flag, so its type says nothing about the operands'.
        let (a, b) = self.pair(lhs, rhs, None)?;
        Ok(V {
            expr: Expr::compare(op, a.expr, b.expr),
            carrier: Carrier::Bool,
        })
    }

    /// An operand that must be a flag per element.
    fn flag(&mut self, operand: &MirOperand) -> Result<V, LowerError> {
        let arg = self.arg(operand)?;
        let v = self.settle(arg, Some(Carrier::Bool))?;
        if v.carrier == Carrier::Bool {
            Ok(v)
        } else {
            Err(internal(format!(
                "a {:?} operand where a flag is read",
                v.carrier
            )))
        }
    }

    /// A boolean lift: both operands are evaluated, as the runner's are.
    fn joined(&mut self, op: ArithOp, args: &[MirOperand]) -> Result<V, LowerError> {
        let [lhs, rhs] = args else {
            return Err(internal("a boolean lift without two operands"));
        };
        let a = self.flag(lhs)?;
        let b = self.flag(rhs)?;
        Ok(V {
            expr: Expr::arith(op, a.expr, b.expr),
            carrier: Carrier::Bool,
        })
    }

    /// The select lift `[mask, then, else]`: the element of `then` where the
    /// mask holds and of `else` elsewhere, a scalar branch taken for every
    /// element. All three are evaluated (they are pure here).
    fn selected(&mut self, args: &[MirOperand], hint: Option<Carrier>) -> Result<V, LowerError> {
        let [mask, then, otherwise] = args else {
            return Err(internal("a select without a mask and two branches"));
        };
        let mask = self.flag(mask)?;
        let (then, otherwise) = self.pair(then, otherwise, hint)?;
        Ok(V {
            expr: expr::select(mask.expr, then.expr, otherwise.expr),
            carrier: then.carrier,
        })
    }

    // ---- transpose ----------------------------------------------------------------

    /// Transpose a literal or runtime shape, using a padded tile when supported.
    /// The scalar fallback maps result row `j`, column `i` to source `i * n + j`.
    fn transpose(
        &mut self,
        m: u64,
        n: u64,
        batched: Option<u64>,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        if m != 0 && n != 0 && self.has_transpose_tail() {
            return self.transpose_tail(m, n, batched);
        }
        let (input, output) = self.single_operation(MirCollectionOp::TensorTranspose)?;
        if input.count == RUNTIME_SHAPED_ELEMENT_COUNT {
            return self.transpose_runtime(input, output, batched);
        }
        let batch = batched.unwrap_or(1);
        let total = transpose_elements(m, n, batch)
            // target: element counts are 64-bit
            .ok_or_else(|| impossible("a transpose of more than 2^64 elements"))?;
        if input.count != total || output.count != total {
            return Err(internal("a transpose whose buffers disagree with its plan"));
        }
        if ((self.tiled_transpose
            && matches!(
                input.cell.scalar,
                ScalarType::F32 | ScalarType::I32 | ScalarType::U32
            ))
            || (self.tiled_transpose_f64 && input.cell.scalar == ScalarType::F64))
            && m != 0
            && n != 0
            && output.cell.scalar == input.cell.scalar
            && n.div_ceil(32) <= self.max_grid[0]
            && m.div_ceil(32) <= self.max_grid[1]
            && batch <= self.max_grid[2]
        {
            // Keep the existing 32-bit index-domain check before choosing the tile.
            u32::try_from(total).map_err(|_| impossible("a transpose extent above 2^32"))?;
            let grid = [
                Size::lit(n.div_ceil(32)),
                Size::lit(m.div_ceil(32)),
                Size::lit(batch),
            ];
            return self.transpose_tile(input, output, expr::lit_u64(m), expr::lit_u64(n), grid);
        }
        let (dims, map) = if batched.is_some() {
            (vec![batch, m, n], vec![0, 2, 1])
        } else {
            (vec![m, n], vec![1, 0])
        };
        let permutation = radix_mir::MirTensorPermute::from_usizes(&map)
            .map_err(|_| internal("an invalid transpose axis map"))?;
        let view = radix_mir::MirStridedView::resolved_permute(dims, &permutation, 0)
            .ok_or_else(|| impossible("a transpose with unrepresentable strides"))?;
        self.copy_strided_view(input, output, &view)
    }

    fn permute(
        &mut self,
        plan: &crate::kernel_plan::PermutePlan,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        crate::kernel_plan::CollectionKernelPlan::Permute(plan.clone())
            .validate()
            .map_err(|_| internal("an invalid permute plan"))?;
        let (input, output) =
            self.single_operation_selected(MirCollectionOp::TensorTranspose, Some(&plan.map))?;
        let plan_workgroup = u64::from(plan.workgroup);
        if input.count != plan.elements
            || output.count != plan.elements
            || input.cell.scalar != output.cell.scalar
            || (plan_workgroup != LANE_WORKGROUP && plan_workgroup != self.lane_workgroup)
        {
            return Err(internal(
                "a permute whose buffers or workgroup disagree with its plan",
            ));
        }
        let axes: Vec<usize> = plan.map.iter().map(|&axis| axis as usize).collect();
        let map = radix_mir::MirTensorPermute::from_usizes(&axes)
            .map_err(|_| internal("an invalid permute axis map"))?;
        let view = radix_mir::MirStridedView::resolved_permute(plan.dims.clone(), &map, 0)
            .ok_or_else(|| impossible("a permute with unrepresentable strides"))?;
        self.copy_strided_view(input, output, &view)
    }

    /// Materialize a static view in logical row-major order. The backing span
    /// and the output count are checked before emitting any indexed loads.
    fn copy_strided_view(
        &mut self,
        input: InBuf,
        output: OutBuf,
        view: &radix_mir::MirStridedView,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        if view.dims().is_empty() {
            return Err(internal("a scalar strided tensor view"));
        }
        let total = view
            .dims()
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| impossible("a strided view of more than 2^64 elements"))?;
        if total == 0 {
            if input.count != 0 || output.count != 0 {
                return Err(internal("an empty strided view with nonempty buffers"));
            }
            return Ok((
                vec![Stmt::Return],
                Launch::linear(Size::lit(self.lane_workgroup), Size::lit(0)),
                false,
            ));
        }
        let last: Vec<_> = view.dims().iter().map(|dim| dim - 1).collect();
        if total != output.count
            || view
                .element_offset(&last)
                .is_none_or(|last| last >= input.count || u32::try_from(last).is_err())
        {
            return Err(internal(
                "a strided view whose buffers disagree with its shape",
            ));
        }
        let word = |value: u64| {
            u32::try_from(value)
                .map(expr::lit_u32)
                // target: device tensor extents are 32-bit
                .map_err(|_| impossible("a transpose extent above 2^32"))
        };
        let position = self.bind(Self::lane_position());
        let mut body = vec![self.state.stmts.remove(0)];
        body.push(Stmt::If {
            cond: expr::ge(position.clone(), word(total)?),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
        // Decode the logical row-major index in view-axis order, then sum the
        // corresponding physical strides. This works for any resolved rank.
        let mut remaining = position.clone();
        let mut source = word(view.offset())?;
        for (&dim, &stride) in view.dims().iter().zip(view.strides()).rev() {
            let extent = word(dim)?;
            let coordinate = self.bind(expr::rem(remaining.clone(), extent.clone()));
            remaining = self.bind(expr::div(remaining, extent));
            source = expr::add(source, expr::mul(coordinate, word(stride)?));
        }
        let source = expr::index(source);
        let load = self.load(&input.name, input.cell, source);
        let stored = self.fit(load, output.cell)?;
        self.state.stmts.push(Stmt::Store {
            target: Place::Buffer {
                param: output.name.clone(),
                index: Box::new(position),
            },
            value: stored,
            width: AccessWidth::W1,
            policy: output.cell.policy,
            align: radix_kir::AlignFact::Element,
        });
        body.append(&mut self.state.stmts);
        let width = self.lane_workgroup;
        let launch = Launch::linear(Size::lit(width), Size::lit(total.div_ceil(width)));
        Ok((body, launch, false))
    }

    /// Whether a transpose is the first operation and later statements do more than copy its
    /// whole-tensor value. Such a tail is evaluated at the transposed lane position.
    fn has_transpose_tail(&self) -> bool {
        let [block] = self.kernel.function.blocks.as_slice() else {
            return false;
        };
        let Some(first) = block.statements.first() else {
            return false;
        };
        if !matches!(
            &first.kind,
            MirStatementKind::RuntimeCall {
                call,
                ..
            } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)
        ) {
            return false;
        }
        block.statements.iter().skip(1).any(|statement| {
            !matches!(
                &statement.kind,
                MirStatementKind::Assign { place, value }
                    if place.projections.is_empty()
                        && match &value.kind {
                            MirValueKind::Operand(MirOperand::Temp(_)) => true,
                            MirValueKind::Operand(MirOperand::Place(from)) => {
                                from.projections.is_empty()
                            }
                            _ => false,
                        }
            )
        })
    }

    /// Fuse supported pointwise statements after a transpose into its existing launch. The
    /// transpose result is bound to the typed MIR destination before the tail is interpreted;
    /// source and result indices remain distinct, so the tail sees the post-transpose shape.
    fn transpose_tail(
        &mut self,
        m: u64,
        n: u64,
        batched: Option<u64>,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        transaction(self, |next| next.transpose_tail_inner(m, n, batched))
    }

    fn transpose_tail_inner(
        &mut self,
        m: u64,
        n: u64,
        batched: Option<u64>,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        let [block] = self.kernel.function.blocks.as_slice() else {
            return Err(not_yet("a kernel of more than one block"));
        };
        let MirStatementKind::RuntimeCall { destination, call } = &block.statements[0].kind else {
            return Err(internal("a transpose tail without its leading transpose"));
        };
        let [MirOperand::Place(source)] = call.args.as_slice() else {
            return Err(not_yet("a transpose over something other than one tensor"));
        };
        let (MirPlaceBase::Local(local), []) = (&source.base, source.projections.as_slice()) else {
            return Err(not_yet(
                "a transpose over something other than a tensor parameter",
            ));
        };
        let Some(ParamInfo::Tensor {
            name, cell, count, ..
        }) = self.projection.infos.get(local).cloned()
        else {
            return Err(not_yet(
                "a transpose over something that is not a tensor parameter",
            ));
        };
        let Some(destination) = destination else {
            return Err(internal("a transpose with no destination"));
        };
        if !destination.projections.is_empty() {
            return Err(not_yet("a transpose written through a projection"));
        }
        let [output] = self.projection.outs.as_slice() else {
            return Err(not_yet("a transpose tail with more than one result"));
        };
        let batch = batched.unwrap_or(1);
        let total = transpose_elements(m, n, batch)
            .ok_or_else(|| impossible("a transpose of more than 2^64 elements"))?;
        if count != total || output.count != total {
            return Err(internal("a transpose whose buffers disagree with its plan"));
        }
        if self.tiled_transpose
            && cell.scalar == ScalarType::F32
            && output.cell.scalar == ScalarType::F32
            && n.div_ceil(TRANSPOSE_TILE_SIDE) <= self.max_grid[0]
            && m.div_ceil(TRANSPOSE_TILE_SIDE) <= self.max_grid[1]
            && batch <= self.max_grid[2]
        {
            u32::try_from(total).map_err(|_| impossible("a transpose extent above 2^32"))?;
            let grid = [
                Size::lit(n.div_ceil(TRANSPOSE_TILE_SIDE)),
                Size::lit(m.div_ceil(TRANSPOSE_TILE_SIDE)),
                Size::lit(batch),
            ];
            return self.transpose_tail_tile(
                &name,
                cell,
                key_of(&destination.base),
                expr::lit_u64(m),
                expr::lit_u64(n),
                grid,
            );
        }
        let word = |value: u64| {
            u32::try_from(value)
                .map(expr::lit_u32)
                .map_err(|_| impossible("a transpose extent above 2^32"))
        };
        // Validate every scalar dimension before allocating bindings or emitting code.
        let total_word = word(total)?;
        let per_head = word(
            m.checked_mul(n)
                .ok_or_else(|| impossible("a transpose of more than 2^64 elements"))?,
        )?;
        let m_word = word(m)?;
        let n_word = word(n)?;
        let position = self.bind(Self::lane_position());
        let position_stmt = self.state.stmts.remove(0);
        let guard = Stmt::If {
            cond: expr::ge(position.clone(), total_word),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        };
        let head = self.bind(expr::div(position.clone(), per_head.clone()));
        let inside = self.bind(expr::rem(position.clone(), per_head.clone()));
        let row = self.bind(expr::div(inside.clone(), m_word.clone()));
        let col = self.bind(expr::rem(inside, m_word));
        let source_index = expr::index(expr::add(
            expr::add(expr::mul(head, per_head), expr::mul(col, n_word)),
            row,
        ));
        let value = self.load(&name, cell, source_index);
        self.state
            .transpose_tail(key_of(&destination.base), Item::One(value), position);
        let returned = self.statements()?;
        self.store_results(&returned)?;
        let mut body = vec![position_stmt, guard];
        body.append(&mut self.state.stmts);
        let width = self.lane_workgroup;
        let launch = Launch::linear(Size::lit(width), Size::lit(total.div_ceil(width)));
        Ok((body, launch, false))
    }

    /// Runtime transpose geometry and indexing read the call-bound source axes directly. The
    /// plan's zero M/N placeholders are not dimensions; `TensorAxisExtent` channels bind them.
    fn transpose_runtime(
        &mut self,
        input: InBuf,
        output: OutBuf,
        batched: Option<u64>,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        if input.count != RUNTIME_SHAPED_ELEMENT_COUNT
            || output.count != RUNTIME_SHAPED_ELEMENT_COUNT
        {
            return Err(internal(
                "a runtime transpose without runtime-shaped buffers",
            ));
        }
        let source_local = self
            .kernel
            .signature
            .resources_by_binding()
            .find(|resource| {
                matches!(resource.kind, MirKernelResourceKind::StorageBuffer)
                    && param_name(resource.binding) == input.name
            })
            .and_then(|resource| resource.source_local)
            .ok_or_else(|| internal("a runtime transpose input without a source parameter"))?;
        let rank = super::extents::tensor_rank(
            self.kernel.function,
            self.kernel.context,
            Some(source_local),
        )?;
        if !(2..=4).contains(&rank) || (rank == 2) != batched.is_none() {
            return Err(not_yet("a runtime transpose rank outside 2 through 4"));
        }
        // Runtime tiles can outnumber scalar workgroups for narrow batches.
        // Their grid must fit for every valid 32-bit element count, on every
        // axis the 2D tile grid and its batch heads use.
        if ((self.tiled_transpose
            && matches!(
                input.cell.scalar,
                ScalarType::F32 | ScalarType::I32 | ScalarType::U32
            ))
            || (self.tiled_transpose_f64 && input.cell.scalar == ScalarType::F64))
            && self
                .max_grid
                .iter()
                .all(|axis| *axis >= u64::from(u32::MAX))
            && output.cell.scalar == input.cell.scalar
        {
            let mut heads = Size::lit(1);
            for axis in 0..rank - 2 {
                heads = heads.times(Size::extent(&input.name, axis));
            }
            let grid = [
                Size::extent(&input.name, rank - 1).div_ceil(Size::lit(32)),
                Size::extent(&input.name, rank - 2).div_ceil(Size::lit(32)),
                heads,
            ];
            let rows = expr::convert(expr::extent_of(&input.name, rank - 2), ScalarType::U64);
            let cols = expr::convert(expr::extent_of(&input.name, rank - 1), ScalarType::U64);
            return self.transpose_tile(input, output, rows, cols, grid);
        }
        let axis = |axis: u8| expr::extent_of(&input.name, axis);
        let rows = axis(rank - 2);
        let cols = axis(rank - 1);
        let position = self.bind(Self::lane_position());
        let per_head = self.bind(expr::mul(rows.clone(), cols.clone()));
        let mut batch = expr::lit_u32(1);
        let mut total_size = Size::lit(1);
        for index in 0..rank {
            total_size = total_size.times(Size::extent(&input.name, index));
            if index < rank - 2 {
                batch = expr::mul(batch, axis(index));
            }
        }
        let total = expr::mul(per_head.clone(), batch);
        let mut body = vec![self.state.stmts.remove(0), self.state.stmts.remove(0)];
        body.push(Stmt::If {
            cond: expr::ge(position.clone(), total),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        });
        let head = self.bind(expr::div(position.clone(), per_head.clone()));
        let inside = self.bind(expr::rem(position.clone(), per_head));
        let row = self.bind(expr::div(inside.clone(), rows.clone()));
        let col = self.bind(expr::rem(inside, rows.clone()));
        let source = expr::index(expr::add(
            expr::add(
                expr::mul(head, expr::mul(rows, cols.clone())),
                expr::mul(col, cols),
            ),
            row,
        ));
        let load = self.load(&input.name, input.cell, source);
        let stored = self.fit(load, output.cell)?;
        self.state.stmts.push(Stmt::Store {
            target: Place::Buffer {
                param: output.name,
                index: Box::new(position),
            },
            value: stored,
            width: AccessWidth::W1,
            policy: output.cell.policy,
            align: radix_kir::AlignFact::Element,
        });
        body.append(&mut self.state.stmts);
        let width = Size::lit(self.lane_workgroup);
        let launch = Launch::linear(width.clone(), total_size.div_ceil(width));
        Ok((body, launch, false))
    }

    /// Load rows coalesced, then write columns coalesced through a padded tile.
    ///
    /// The launch is a literal 32×8 workgroup per tile: `grid` holds the tile
    /// columns, tile rows and batch heads, one workgroup each.
    fn transpose_tile(
        &mut self,
        input: InBuf,
        output: OutBuf,
        rows: Expr,
        cols: Expr,
        grid: [Size; 3],
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        let tile = self.transpose_tile_lane(rows, cols, input.cell.scalar);
        let mut body = std::mem::take(&mut self.state.stmts);
        for step in 0..4 {
            let (cond, source, shared) = tile.load(step);
            body.push(Stmt::If {
                cond,
                then_block: vec![Stmt::Store {
                    target: expr::shared_at(TRANSPOSE_TILE, shared),
                    value: expr::load(expr::buffer_at(&input.name, source)),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                }],
                else_block: Vec::new(),
            });
        }
        body.push(Stmt::Barrier);
        self.state.window.set_base(ReadWindow::Skip { skip: 0 });
        for step in 0..4 {
            let (cond, dest, shared) = tile.write(step);
            body.push(Stmt::If {
                cond,
                then_block: vec![Stmt::Store {
                    target: expr::buffer_at(&output.name, dest),
                    value: expr::load(expr::shared_at(TRANSPOSE_TILE, shared)),
                    width: AccessWidth::W1,
                    policy: output.cell.policy,
                    align: radix_kir::AlignFact::Element,
                }],
                else_block: Vec::new(),
            });
        }
        Ok((body, transpose_tile_launch(grid), true))
    }

    /// The tiled transpose with its pointwise tail fused: the coalesced loads and the
    /// barrier of [`Self::transpose_tile`], then the tail evaluated at each of the four
    /// transposed cells this lane owns, over that cell's shared value.
    ///
    /// The launch is a literal 32×8 workgroup per tile: `grid` holds the tile
    /// columns, tile rows and batch heads, one workgroup each.
    fn transpose_tail_tile(
        &mut self,
        source: &str,
        cell: Cell,
        destination: Key,
        rows: Expr,
        cols: Expr,
        grid: [Size; 3],
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        let tile = self.transpose_tile_lane(rows, cols, cell.scalar);
        let mut body = std::mem::take(&mut self.state.stmts);
        for step in 0..4 {
            let (cond, index, shared) = tile.load(step);
            body.push(Stmt::If {
                cond,
                then_block: vec![Stmt::Store {
                    target: expr::shared_at(TRANSPOSE_TILE, shared),
                    value: expr::load(expr::buffer_at(source, index)),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                }],
                else_block: Vec::new(),
            });
        }
        body.push(Stmt::Barrier);
        self.state.window.set_base(ReadWindow::Skip { skip: 0 });
        for step in 0..4 {
            let (cond, index, shared) = tile.write(step);
            let start = self.state.stmts.len();
            let position = self.bind(index);
            let value = V {
                expr: widen(
                    expr::load(expr::shared_at(TRANSPOSE_TILE, shared)),
                    cell.scalar,
                    cell.carrier,
                ),
                carrier: cell.carrier,
            };
            let value = self.bind_v(value);
            self.state
                .transpose_tail(destination, Item::One(value), position);
            let returned = self.statements()?;
            self.store_results(&returned)?;
            let step_body = self.state.stmts.split_off(start);
            debug_assert!(!step_body.is_empty(), "a transpose tail stores a result");
            body.push(Stmt::If {
                cond,
                then_block: step_body,
                else_block: Vec::new(),
            });
        }
        Ok((body, transpose_tile_launch(grid), true))
    }

    /// Declare the padded shared tile and bind this lane's place in it. The
    /// workgroup is a literal 32×8 grid: `thread_x` is the lane's column,
    /// `thread_y` its row step, and the launch's `group_x`/`group_y`/`group_z`
    /// are the tile's column, row and batch head.
    fn transpose_tile_lane(&mut self, rows: Expr, cols: Expr, scalar: ScalarType) -> TileLane {
        self.shared.push(radix_kir::program::SharedArray {
            name: TRANSPOSE_TILE.to_owned(),
            elem: KirType::Scalar(scalar),
            len: Size::lit(TRANSPOSE_TILE_SIDE * (TRANSPOSE_TILE_SIDE + 1)),
            stride: None,
            max_len: None,
        });
        let tile = expr::lit_u64(TRANSPOSE_TILE_SIDE);
        let wide = |thread: Expr| expr::convert(thread, ScalarType::U64);
        let tile_row = self.bind(expr::mul(
            wide(expr::group_id(radix_kir::ir::Axis::Y)),
            tile.clone(),
        ));
        let tile_col = self.bind(expr::mul(
            wide(expr::group_id(radix_kir::ir::Axis::X)),
            tile,
        ));
        let x = wide(expr::thread_id(radix_kir::ir::Axis::X));
        let y = wide(expr::thread_id(radix_kir::ir::Axis::Y));
        let head_base = self.bind(expr::mul(
            wide(expr::group_id(radix_kir::ir::Axis::Z)),
            expr::mul(rows.clone(), cols.clone()),
        ));
        TileLane {
            head_base,
            tile_row,
            tile_col,
            x,
            y,
            rows,
            cols,
        }
    }

    fn parameter_origins(&self) -> BTreeMap<Key, SlotOrigin> {
        self.projection
            .infos
            .iter()
            .filter_map(|(local, info)| {
                matches!(info, ParamInfo::Tensor { .. }).then_some((
                    Key::Local(local.0),
                    SlotOrigin::Parameter(Key::Local(local.0)),
                ))
            })
            .collect()
    }

    /// The input tensor and result of a body whose operation reads one unchanged tensor
    /// parameter and whose result provenance reaches the ABI output and actual return.
    fn single_operation(&self, op: MirCollectionOp) -> Result<(InBuf, OutBuf), LowerError> {
        self.single_operation_selected(op, None)
    }

    fn single_operation_selected(
        &self,
        op: MirCollectionOp,
        permutation: Option<&[u8]>,
    ) -> Result<(InBuf, OutBuf), LowerError> {
        let (input, origins) = self.scan_single_operation(op, permutation)?;
        let output = self.operation_output(&origins, true)?;
        Ok((input, output))
    }

    fn scan_single_operation(
        &self,
        op: MirCollectionOp,
        permutation: Option<&[u8]>,
    ) -> Result<(InBuf, BTreeMap<Key, SlotOrigin>), LowerError> {
        let function = self.kernel.function;
        let [block] = function.blocks.as_slice() else {
            return Err(not_yet("a kernel of more than one block"));
        };
        let mut origins = self.parameter_origins();
        let mut operation: Option<(String, Cell, u64)> = None;
        let mut composed: Option<Vec<u8>> = None;
        let mut last_result: Option<Key> = None;
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    if !place.projections.is_empty() {
                        return Err(not_yet("a projected write in a single-operation body"));
                    }
                    let source = copy_source(value)?;
                    let destination = key_of(&place.base);
                    if let Some(source) = source {
                        if permutation.is_some() && Some(source) == last_result {
                            last_result = Some(destination);
                        }
                        copy_origin(&mut origins, &source, destination);
                    } else {
                        return Err(not_yet("a non-copy statement in a single-operation body"));
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    if operation.is_some() && permutation.is_none() {
                        return Err(not_yet("a kernel body that is not one operation"));
                    }
                    let recognized = match (&call.intrinsic, permutation) {
                        (MirIntrinsic::TensorPermute(_), Some(_)) => true,
                        (MirIntrinsic::Collection(called), None) => matches!(
                            (op, *called),
                            (MirCollectionOp::Sum, MirCollectionOp::Sum)
                                | (MirCollectionOp::TensorMean, MirCollectionOp::TensorMean)
                                | (MirCollectionOp::TensorMax, MirCollectionOp::TensorMax)
                                | (MirCollectionOp::TensorMin, MirCollectionOp::TensorMin)
                                | (
                                    MirCollectionOp::TensorTranspose,
                                    MirCollectionOp::TensorTranspose
                                )
                        ),
                        _ => false,
                    };
                    if !recognized {
                        return Err(internal("an operation the plan does not name"));
                    }
                    let source_key = match call.args.as_slice() {
                        [MirOperand::Place(place)] if place.projections.is_empty() => {
                            key_of(&place.base)
                        }
                        [MirOperand::Temp(temp)] => Key::Temp(temp.0),
                        [MirOperand::Place(_)] => {
                            return Err(not_yet("an operation over a projected tensor"));
                        }
                        _ => {
                            return Err(not_yet(
                                "an operation over something other than one tensor",
                            ));
                        }
                    };
                    let Some(input_local) = self.kernel.signature.input.source_local else {
                        return Err(not_yet("an operation without a selected tensor input"));
                    };
                    let input_key = Key::Local(input_local.0);
                    if operation.is_some() {
                        if permutation.is_none()
                            || Some(source_key) != last_result
                            || origins.get(&source_key) != Some(&SlotOrigin::OperationResult)
                        {
                            return Err(not_yet(
                                "a permutation chain with an independently observed intermediate",
                            ));
                        }
                    } else {
                        let Some(SlotOrigin::Parameter(parameter_key)) =
                            origins.get(&source_key).copied()
                        else {
                            let form = match source_key {
                                Key::Local(local)
                                    if self.projection.infos.contains_key(&MirLocalId(local)) =>
                                {
                                    "an operation over an overwritten tensor parameter"
                                }
                                _ => "an operation over a value that is not a tensor parameter",
                            };
                            return Err(not_yet(form));
                        };
                        if parameter_key != input_key {
                            return Err(not_yet(
                                "an operation over an overwritten tensor parameter",
                            ));
                        }
                    }
                    if let MirIntrinsic::TensorPermute(map) = &call.intrinsic {
                        let next = if let Some(current) = &composed {
                            map.as_slice()
                                .iter()
                                .map(|&axis| current.get(axis as usize).copied())
                                .collect::<Option<Vec<_>>>()
                                .ok_or_else(|| internal("an inconsistent permutation chain"))?
                        } else {
                            map.as_slice().to_vec()
                        };
                        composed = Some(next);
                    }
                    let Some(ParamInfo::Tensor {
                        name, cell, count, ..
                    }) = self.projection.infos.get(&input_local).cloned()
                    else {
                        return Err(not_yet(
                            "an operation over a value that is not a tensor parameter",
                        ));
                    };
                    let Some(destination) = destination else {
                        return Err(not_yet("an operation without a whole-slot destination"));
                    };
                    if !destination.projections.is_empty() {
                        return Err(not_yet("an operation written through a projection"));
                    }
                    let result_key = key_of(&destination.base);
                    if operation.is_some() {
                        origins.retain(|_, origin| *origin != SlotOrigin::OperationResult);
                    }
                    origins.insert(result_key, SlotOrigin::OperationResult);
                    last_result = Some(result_key);
                    operation = Some((name, cell, count));
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    let tuple_read = function.blocks.iter().any(|block| {
                        block.statements.iter().any(|statement| {
                            radix_mir::read_analysis::statement_read_slots(statement)
                                .contains(&destination.base)
                        }) || radix_mir::read_analysis::terminator_read_slots(
                            &block.terminator.kind,
                        )
                        .contains(&destination.base)
                    });
                    if aggregate.kind == radix_mir::MirAggregateKind::Tuple && !tuple_read {
                        continue;
                    }
                    let radix_mir::MirAggregateFields::Ordered(items) = &aggregate.fields else {
                        return Err(not_yet("a non-tuple permutation result"));
                    };
                    let [radix_mir::MirAggregateItem::Operand(operand)] = items.as_slice() else {
                        return Err(not_yet("a permutation tuple with multiple results"));
                    };
                    if aggregate.kind != radix_mir::MirAggregateKind::Tuple
                        || !destination.projections.is_empty()
                    {
                        return Err(not_yet("a non-tuple permutation result"));
                    }
                    let key = match operand {
                        MirOperand::Place(place) if place.projections.is_empty() => {
                            key_of(&place.base)
                        }
                        MirOperand::Temp(temp) => Key::Temp(temp.0),
                        _ => return Err(not_yet("a projected permutation tuple result")),
                    };
                    if origins.get(&key) != Some(&SlotOrigin::OperationResult) {
                        return Err(not_yet("a permutation tuple not produced by the operation"));
                    }
                    origins.insert(key_of(&destination.base), SlotOrigin::OperationResult);
                }
                MirStatementKind::Call { .. } => {
                    return Err(not_yet("a non-copy statement in a single-operation body"));
                }
            }
        }
        let Some((name, cell, count)) = operation else {
            return Err(not_yet("a kernel body that is not one operation"));
        };
        if permutation.is_some() && composed.as_deref() != permutation {
            return Err(internal("a permutation chain that disagrees with its plan"));
        }
        Ok((InBuf { name, cell, count }, origins))
    }

    /// The result buffer of a body whose operation result `origins` marks,
    /// checking that the ABI output and the return hold it.
    fn operation_output(
        &self,
        origins: &BTreeMap<Key, SlotOrigin>,
        allow_return_alias: bool,
    ) -> Result<OutBuf, LowerError> {
        let function = self.kernel.function;
        let [block] = function.blocks.as_slice() else {
            return Err(not_yet("a kernel of more than one block"));
        };
        let returned = match &block.terminator.kind {
            MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if place.projections.is_empty() =>
            {
                Some(key_of(&place.base))
            }
            MirTerminatorKind::Return(Some(MirOperand::Temp(temp))) => Some(Key::Temp(temp.0)),
            MirTerminatorKind::Return(None) => None,
            MirTerminatorKind::Return(Some(_)) => {
                return Err(not_yet(
                    "a single-operation return that is not a whole slot",
                ));
            }
            _ => return Err(not_yet("a single-operation body that does not return")),
        };
        let [out] = self.projection.outs.as_slice() else {
            return Err(not_yet("an operation with more than one result"));
        };
        let output_key = out.local.map(|local| Key::Local(local.0));
        let final_origin = |key: Key| origins.get(&key) == Some(&SlotOrigin::OperationResult);
        if out.parameter {
            let Some(output_key) = output_key else {
                return Err(not_yet("a writable parameter output without a local"));
            };
            if !final_origin(output_key) {
                return Err(not_yet("a writable output not produced by the operation"));
            }
            if returned.is_some_and(|returned| returned != output_key || !final_origin(returned)) {
                return Err(not_yet(
                    "a returned value disconnected from the writable output",
                ));
            }
        } else {
            if let Some(output_key) = output_key
                && (!final_origin(output_key)
                    || returned.is_some_and(|returned| {
                        !final_origin(returned) || (!allow_return_alias && returned != output_key)
                    }))
            {
                return Err(not_yet(
                    "a result resource not tied to the returned operation value",
                ));
            }
            if output_key.is_none() && returned.is_none() {
                return Err(not_yet(
                    "a result resource without a returned operation value",
                ));
            }
            if let Some(returned) = returned
                && !final_origin(returned)
            {
                return Err(not_yet(
                    "a result resource not tied to the returned operation value",
                ));
            }
        }
        Ok(OutBuf {
            name: out.name.clone(),
            cell: out.cell,
            count: out.count,
        })
    }

    /// The result of a reduction whose operand a body of elementwise statements
    /// computes: a lane stage over the plan's length evaluates those statements
    /// as one element would and writes the operand to a scratch, which the fold
    /// then reads. Only the forms [`Self::statements`] already reads are taken;
    /// every other one is refused by name there.
    fn computed_operand(
        &mut self,
        plan: &crate::kernel_plan::ReductionPlan,
        called: MirCollectionOp,
    ) -> Result<(ReductionSource, OutBuf), LowerError> {
        transaction(self, |next| next.computed_operand_inner(plan, called))
    }

    fn computed_operand_inner(
        &mut self,
        plan: &crate::kernel_plan::ReductionPlan,
        called: MirCollectionOp,
    ) -> Result<(ReductionSource, OutBuf), LowerError> {
        let ReductionScan {
            origins,
            tail_from,
            stop,
            operand,
            direct_input,
        } = self.scan_reduction(called)?;
        // The fold stores every partial to the scratch the tail reads, so the
        // tail's ascending chain folds the same cells in the order the host
        // combine does: its value is the host-combined result. A tail admits
        // a literal Sum or Mean plan of at most REDUCTION_TAIL_PARTIALS_MAX
        // partials; the rest refuses by name. The refusals guarding what a
        // tail may read and store below are unchanged.
        if tail_from.is_some() && plan.partials != 1 {
            if plan.partials == RUNTIME_SHAPED_ELEMENT_COUNT {
                return Err(not_yet("a tree reduction tail over a run-time shaped plan"));
            }
            if !matches!(plan.op, ReduceOp::Sum | ReduceOp::Mean) {
                return Err(not_yet(
                    "a tree reduction tail over more than one Max or Min partial",
                ));
            }
            if plan.partials > REDUCTION_TAIL_PARTIALS_MAX {
                return Err(not_yet(format!(
                    "a tree reduction tail over more than {REDUCTION_TAIL_PARTIALS_MAX} partials"
                )));
            }
        }
        // An operand that is the selected tensor parameter read where it lies
        // (a copy forward may have carried it there) needs no stage ahead of
        // the fold: the fold reads the parameter, as a single operation does.
        let direct = direct_input;
        let output = self.operation_output(&origins, false)?;
        self.build_reduction_tail(plan.partials, tail_from)?;
        if let Some(input) = direct {
            return Ok((ReductionSource::Parameter(input), output));
        }
        let axes = self.operand_shape(&operand)?;
        let dims = literal_dims(&axes);
        let runtime_buffer = if plan.length == RUNTIME_SHAPED_ELEMENT_COUNT {
            let mut matching: Vec<_> = self
                .projection
                .infos
                .values()
                .filter_map(|info| match info {
                    ParamInfo::Tensor {
                        name,
                        count,
                        shape: Some(shape),
                        ..
                    } if *count == RUNTIME_SHAPED_ELEMENT_COUNT && *shape == axes => {
                        Some(name.clone())
                    }
                    _ => None,
                })
                .collect();
            matching.sort();
            Some(matching.into_iter().next().ok_or_else(|| {
                not_yet("a run-time reduction operand without a matching parameter shape")
            })?)
        } else {
            None
        };
        let length = if let Some(dims) = &dims {
            dims.iter()
                .try_fold(1_u64, |total, dim| total.checked_mul(*dim))
                .ok_or_else(|| impossible("a tensor of more than 2^64 elements"))?
        } else {
            RUNTIME_SHAPED_ELEMENT_COUNT
        };
        if length != plan.length {
            return Err(internal(
                "a reduction whose operand disagrees with its plan",
            ));
        }
        // The prologue stage: one lane per element of the operand, the body up
        // to the reduction read as that element would.
        self.state.clear_stage();
        self.explicit.clear();
        self.domain = if let Some(buffer) = &runtime_buffer {
            let rank =
                u8::try_from(axes.len()).map_err(|_| impossible("a tensor axis above 255"))?;
            if rank == 0 {
                return Err(not_yet("a run-time reduction of rank zero"));
            }
            ResultDomain::Runtime {
                buffer: buffer.clone(),
                rank,
                axes,
            }
        } else {
            ResultDomain::Literal {
                count: length,
                dims,
            }
        };
        let single = length == 1;
        let mut body = Vec::new();
        if single {
            self.state.lane = expr::lit_u32(0);
        } else {
            let past = match &self.domain {
                ResultDomain::Literal { count, .. } => expr::lit_u32(
                    u32::try_from(*count)
                        .map_err(|_| impossible("a reduction extent above 2^32"))?,
                ),
                ResultDomain::Runtime { buffer, rank, .. } => expr::index(
                    (0..*rank)
                        .map(|axis| expr::extent_of(buffer, axis))
                        .reduce(expr::mul)
                        .ok_or_else(|| internal("a run-time reduction of rank zero"))?,
                ),
            };
            let position = self.bind(Self::lane_position());
            body.push(self.state.stmts.remove(0));
            body.push(Stmt::If {
                cond: expr::ge(position.clone(), past),
                then_block: vec![Stmt::Return],
                else_block: Vec::new(),
            });
            self.state.lane = position;
        }
        self.in_read_window(
            ReadWindow::StopBefore {
                at: stop,
                roots: operand.clone(),
            },
            |this| this.statements(),
        )?;
        let Item::One(value) = self.item(&operand, None)? else {
            return Err(not_yet("a reduction over something that is not a tensor"));
        };
        if value.carrier != Carrier::F32 {
            return Err(not_yet("a reduction over elements that are not f32"));
        }
        if !self.explicit.is_empty() {
            return Err(not_yet("a reduction whose body also stores a result"));
        }
        body.append(&mut self.state.stmts);
        // Keep the exact grid position visible to KIR's disjoint-store proof;
        // the guarded u32 lane denotes the same index on every active lane.
        body.push(Stmt::Store {
            target: expr::scratch_at(
                REDUCTION_OPERAND,
                expr::add(
                    expr::mul(expr::group_x(), expr::group_size_x()),
                    expr::thread_x(),
                ),
            ),
            value: value.expr,
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        });
        let size = match &self.domain {
            ResultDomain::Literal { count, .. } => Size::lit(*count),
            ResultDomain::Runtime { buffer, rank, .. } => (0..*rank)
                .map(|axis| Size::extent(buffer, axis))
                .reduce(Size::times)
                .ok_or_else(|| internal("a run-time reduction of rank zero"))?,
        };
        let launch = if single {
            Launch::linear(Size::lit(1), Size::lit(1))
        } else {
            let width = Size::lit(self.lane_workgroup);
            Launch::linear(width.clone(), size.clone().div_ceil(width))
        };
        // The fold reads the scratch afresh: the prologue's values are not its.
        self.state.finish_operand(
            (REDUCTION_OPERAND.to_owned(), ScalarType::F32, size),
            PendingStage { body, launch },
        );
        Ok((
            ReductionSource::Computed {
                cell: Cell {
                    scalar: ScalarType::F32,
                    policy: StorePolicy::Plain,
                    carrier: Carrier::F32,
                    range: None,
                },
                count: plan.length,
                runtime_buffer,
            },
            output,
        ))
    }

    /// The tail stage: one lane reads the partials the fold stored to its
    /// scratch, folds them in the host combine's ascending order, and lowers
    /// the statements after the reduction over that value, storing the value
    /// they leave to the slot the body returns (or to the output slot
    /// directly). Only a single-partial plan or a bounded Sum or Mean
    /// multi-partial plan reaches here.
    fn build_reduction_tail(
        &mut self,
        partials: u64,
        tail_from: Option<(usize, Key)>,
    ) -> Result<(), LowerError> {
        let Some((start, destination)) = tail_from else {
            return Ok(());
        };
        self.state.clear_stage();
        self.explicit.clear();
        self.domain = ResultDomain::Literal {
            count: 1,
            dims: None,
        };
        self.state.lane = expr::lit_u32(0);
        let partial = reduction_tail_partials(partials, |value| self.bind(value));
        self.state.slots.insert(
            destination,
            Item::One(V {
                expr: partial,
                carrier: Carrier::F32,
            }),
        );
        let returned = self.in_read_window(ReadWindow::From { start }, |this| this.statements())?;
        if !self.explicit.is_empty() {
            return Err(not_yet("a tree reduction tail that also stores a result"));
        }
        self.store_results(&returned)?;
        let body = std::mem::take(&mut self.state.stmts);
        self.state.finish_tail(
            (
                REDUCTION_TOTAL.to_owned(),
                ScalarType::F32,
                Size::lit(partials),
            ),
            PendingStage {
                body,
                launch: Launch::linear(Size::lit(1), Size::lit(1)),
            },
        );
        Ok(())
    }

    /// Whether a tail statement's read carries the reduction's result. A
    /// constant reads nothing; a slot whose origin is the result holds the
    /// one value a tail may compute on. Any other slot is refused by name:
    /// the tail stage reads only what the fold stored.
    fn tail_read(
        &self,
        read: &MirOperand,
        origins: &BTreeMap<Key, SlotOrigin>,
    ) -> Result<bool, LowerError> {
        let origin = match read {
            MirOperand::Constant(_) => return Ok(false),
            MirOperand::Place(place) if place.projections.is_empty() => {
                if let MirPlaceBase::Local(local) = place.base
                    && matches!(
                        self.projection.infos.get(&local),
                        Some(ParamInfo::Scalar { .. })
                    )
                    && !origins.contains_key(&key_of(&place.base))
                {
                    return Ok(false);
                }
                origins.get(&key_of(&place.base))
            }
            MirOperand::Temp(temp) => origins.get(&Key::Temp(temp.0)),
            _ => {
                return Err(not_yet(
                    "a computed tree reduction tail over a projected or inlined value",
                ));
            }
        };
        match origin {
            Some(SlotOrigin::OperationResult) => Ok(true),
            Some(SlotOrigin::TailConstant) => Ok(false),
            Some(SlotOrigin::Parameter(_)) => Err(not_yet(
                "a computed tree reduction tail over a tensor parameter",
            )),
            None => Err(not_yet(
                "a computed tree reduction tail over something that is not its reduction result",
            )),
        }
    }

    fn scan_reduction(&self, called: MirCollectionOp) -> Result<ReductionScan, LowerError> {
        let function = self.kernel.function;
        let [block] = function.blocks.as_slice() else {
            return Err(not_yet("a kernel of more than one block"));
        };
        let mut origins = self.parameter_origins();
        // The scan is local until every refusal has passed.
        let mut reduction = ReductionProgress::Before;
        let mut direct_input = None;
        for (index, statement) in block.statements.iter().enumerate() {
            match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    if !place.projections.is_empty() {
                        return Err(not_yet("a projected write in a single-operation body"));
                    }
                    let destination = key_of(&place.base);
                    // A whole-slot copy carries its source's origin; any other
                    // value is a statement in its own right.
                    let copied = copy_source(value)?;
                    if let Some(source) = copied {
                        copy_origin(&mut origins, &source, destination);
                        continue;
                    }
                    // Past the reduction a statement of its own is the body's
                    // tail: the tail stage lowers it over the fold's result,
                    // so its reads must carry that result (or be constants).
                    if reduction.has_fold() {
                        let Some(reads) = tail_reads(&value.kind) else {
                            return Err(not_yet(
                                "a computed tree reduction tail over a value that is not an operand, a unary or a binary",
                            ));
                        };
                        reduction = reduction.mark_tail();
                        let mut result = false;
                        for read in reads {
                            result |= self.tail_read(read, &origins)?;
                        }
                        if result {
                            origins.insert(destination, SlotOrigin::OperationResult);
                        } else {
                            origins.insert(destination, SlotOrigin::TailConstant);
                        }
                        continue;
                    }
                    origins.remove(&destination);
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    if reduction.has_fold() {
                        if call.intrinsic == MirIntrinsic::Collection(called) {
                            return Err(not_yet(
                                "a computed tree reduction with a second reduction",
                            ));
                        }
                        // A statement past the reduction is the body's tail:
                        // the tail stage lowers it over the fold's result.
                        reduction = reduction.mark_tail();
                        let mut result = false;
                        for arg in &call.args {
                            result |= self.tail_read(arg, &origins)?;
                        }
                        if let Some(place) = destination {
                            if !place.projections.is_empty() {
                                return Err(not_yet("an operation written through a projection"));
                            }
                            if result {
                                origins.insert(key_of(&place.base), SlotOrigin::OperationResult);
                            } else {
                                origins.insert(key_of(&place.base), SlotOrigin::TailConstant);
                            }
                        }
                        continue;
                    }
                    if call.intrinsic != MirIntrinsic::Collection(called) {
                        // A statement ahead of the reduction: its destination
                        // holds a computed value, not a tensor parameter.
                        if let Some(place) = destination {
                            if !place.projections.is_empty() {
                                return Err(not_yet("an operation written through a projection"));
                            }
                            origins.remove(&key_of(&place.base));
                        }
                        continue;
                    }
                    let [operand] = call.args.as_slice() else {
                        return Err(not_yet("an operation over something other than one tensor"));
                    };
                    let Some(destination) = destination else {
                        return Err(not_yet("an operation without a whole-slot destination"));
                    };
                    if !destination.projections.is_empty() {
                        return Err(not_yet("an operation written through a projection"));
                    }
                    direct_input = self.direct_reduction_input(operand, &origins);
                    origins.insert(key_of(&destination.base), SlotOrigin::OperationResult);
                    reduction =
                        ReductionProgress::begin(index, operand.clone(), key_of(&destination.base));
                }
                MirStatementKind::Call { .. } | MirStatementKind::Construct { .. } => {
                    return Err(not_yet("a non-copy statement in a single-operation body"));
                }
            }
        }
        let Some((stop, operand, destination, has_tail)) = reduction.finish() else {
            return Err(not_yet("a kernel body that is not one operation"));
        };
        let tail_from = has_tail.then_some((stop + 1, destination));
        Ok(ReductionScan {
            origins,
            tail_from,
            stop,
            operand,
            direct_input,
        })
    }

    /// The input of a reduction whose operand is the selected tensor parameter
    /// read where it lies, through whatever whole-slot copies carried it
    /// there: the fold reads the parameter, as a single operation does.
    fn direct_reduction_input(
        &self,
        operand: &MirOperand,
        origins: &BTreeMap<Key, SlotOrigin>,
    ) -> Option<InBuf> {
        let source_key = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => key_of(&place.base),
            MirOperand::Temp(temp) => Key::Temp(temp.0),
            _ => return None,
        };
        let Some(SlotOrigin::Parameter(parameter_key)) = origins.get(&source_key) else {
            return None;
        };
        let Some(input_local) = self.kernel.signature.input.source_local else {
            return None;
        };
        if *parameter_key != Key::Local(input_local.0) {
            return None;
        }
        let Some(ParamInfo::Tensor {
            name, cell, count, ..
        }) = self.projection.infos.get(&input_local)
        else {
            return None;
        };
        Some(InBuf {
            name: name.clone(),
            cell: *cell,
            count: *count,
        })
    }

    /// The axes of the tensor `operand` names.
    fn operand_shape(&self, operand: &MirOperand) -> Result<Vec<Axis>, LowerError> {
        let function = self.kernel.function;
        let temp_ty = |temp: MirTempId| {
            function
                .temps
                .iter()
                .find(|entry| entry.id == temp)
                .map(|entry| entry.ty)
        };
        let ty = match operand {
            MirOperand::Temp(temp) => temp_ty(*temp),
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Local(local) => local_type(function, local),
                MirPlaceBase::Temp(temp) => temp_ty(temp),
            },
            MirOperand::Value(id) => function
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .find_map(|statement| match &statement.kind {
                    MirStatementKind::Assign { value, .. } if value.id == *id => Some(value.ty),
                    _ => None,
                }),
            MirOperand::Constant(_) => None,
        };
        let ty = ty.ok_or_else(|| not_yet("a reduction over something that is not a tensor"))?;
        tensor_axes(self.kernel.context, ty)
            .ok_or_else(|| not_yet("a reduction over something that is not a tensor"))
    }

    // ---- tree reduction -----------------------------------------------------------

    /// Each workgroup of the plan's grid folds its slice into one partial: lane
    /// `l` of group `w` accumulates source elements `w * ws + l`, `+ stride`,
    /// ..., then the halving tree combines the lanes, and the first lane stores
    /// the partial at `w`. The fold's domain is padded with the identity (the
    /// first element for an extremum) where a lane has no element, and its
    /// partial count is raised to a whole number of subgroups: extra partials
    /// hold only identities, which a halving tree adds exactly.
    fn reduction(
        &mut self,
        plan: &crate::kernel_plan::ReductionPlan,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        transaction(self, |next| next.reduction_inner(plan))
    }

    fn reduction_inner(
        &mut self,
        plan: &crate::kernel_plan::ReductionPlan,
    ) -> Result<(Vec<Stmt>, Launch, bool), LowerError> {
        // A launch-bound length keeps the marker in both counts: the length, the launch grid
        // and the partial count are read from the extents bound at launch, never arithmetically
        // from the marker.
        let runtime = match reduction_runtime(
            plan.length,
            plan.partials,
            RUNTIME_SHAPED_ELEMENT_COUNT,
        ) {
            Some(runtime) => runtime,
            None => {
                return Err(internal(
                    "a reduction plan whose length and partial count disagree on the run-time marker",
                ));
            }
        };
        let called = match plan.op {
            ReduceOp::Sum => MirCollectionOp::Sum,
            ReduceOp::Mean => MirCollectionOp::TensorMean,
            ReduceOp::Max => MirCollectionOp::TensorMax,
            ReduceOp::Min => MirCollectionOp::TensorMin,
        };
        let (source, output) = match self.single_operation(called) {
            Ok((input, output)) => (ReductionSource::Parameter(input), output),
            Err(_) => self.computed_operand(plan, called)?,
        };
        let (cell, count) = match &source {
            ReductionSource::Parameter(input) => (input.cell, input.count),
            ReductionSource::Computed { cell, count, .. } => (*cell, *count),
        };
        if cell.scalar != ScalarType::F32 || output.cell.scalar != ScalarType::F32 {
            return Err(not_yet("a reduction over elements that are not f32"));
        }
        if runtime {
            if count != RUNTIME_SHAPED_ELEMENT_COUNT || output.count != RUNTIME_SHAPED_ELEMENT_COUNT
            {
                return Err(internal(
                    "a run-time reduction whose buffers are not run-time shaped",
                ));
            }
        } else if count != plan.length || output.count != plan.partials {
            return Err(internal("a reduction whose buffers disagree with its plan"));
        }
        let narrow = |value: u64| {
            // target: device tensor extents are 32-bit
            u32::try_from(value).map_err(|_| impossible("a reduction extent above 2^32"))
        };
        let lanes_plan = u64::from(plan.workgroup_x);
        let folded = u32::try_from(lanes_plan.max(u64::from(FOLD_LANES)))
            // target: a workgroup is at most 32 bits wide
            .map_err(|_| impossible("a reduction workgroup above 2^32"))?;
        if !folded.is_power_of_two() || !plan.workgroup_x.is_power_of_two() {
            return Err(not_yet("a reduction workgroup that is not a power of two"));
        }
        let first = self.state.allocate(2);
        let var = VarId(first);
        let result = VarId(first + 1);
        let index = Expr::Var(var);
        let group = expr::convert(expr::group_x(), ScalarType::U64);
        let lane = expr::convert(
            expr::rem(index.clone(), expr::lit_u32(folded)),
            ScalarType::U64,
        );
        // The grid covers the source, so a lane's stride is at least the length and the fold
        // runs exactly one round; its domain is the workgroup's own lanes, or the sub-group
        // width when that is wider.
        let (length, count, groups, at) = if runtime {
            let source_name = match &source {
                ReductionSource::Parameter(input) => &input.name,
                ReductionSource::Computed {
                    runtime_buffer: Some(name),
                    ..
                } => name,
                ReductionSource::Computed { .. } => {
                    return Err(internal("a run-time reduction without extents"));
                }
            };
            let source_local = self
                .kernel
                .signature
                .resources_by_binding()
                .find(|resource| {
                    matches!(resource.kind, MirKernelResourceKind::StorageBuffer)
                        && param_name(resource.binding) == *source_name
                })
                .and_then(|resource| resource.source_local)
                .ok_or_else(|| internal("a run-time reduction input without a source parameter"))?;
            let rank = super::extents::tensor_rank(
                self.kernel.function,
                self.kernel.context,
                Some(source_local),
            )?;
            let mut size = Size::lit(1);
            let mut length = expr::lit_u64(1);
            for axis in 0..rank {
                size = size.times(Size::extent(source_name, axis));
                // A product of extents is an element count, so it is computed in 64 bits.
                length = expr::mul(
                    length,
                    expr::convert(expr::extent_of(source_name, axis), ScalarType::U64),
                );
            }
            let groups = size.div_ceil(Size::lit(lanes_plan));
            // The length binds as a statement before the fold reads it: a fold
            // element is one expression and cannot host the checked product of
            // extents, so that tree lands here, where an overflow keeps its fault.
            let first = self.state.allocate(1);
            let length_var = VarId(first);
            self.state.stmts.push(Stmt::Let {
                var: length_var,
                value: length,
            });
            let length = Expr::Var(length_var);
            // The one round starts at the group's own lanes; there is no literal stride to add.
            // The element's index arithmetic cannot fault, so it runs in the ring word: a group
            // word times the workgroup width stays below 2^63, where the ring word is exact.
            let at = Expr::arith(
                ArithOp::WrapAdd,
                Expr::arith(ArithOp::WrapMul, group, expr::lit_u64(lanes_plan)),
                lane.clone(),
            );
            (length, u64::from(folded), groups, at)
        } else {
            let length = plan.length;
            let partials = plan.partials;
            let stride = lanes_plan
                .checked_mul(partials)
                // target: a launch grid is at most 64 bits of lanes
                .ok_or_else(|| impossible("a reduction grid of more than 2^64 lanes"))?;
            let rounds = length.div_ceil(stride);
            let count = rounds * u64::from(folded);
            narrow(length)?;
            narrow(partials)?;
            let round = expr::convert(
                expr::div(index.clone(), expr::lit_u32(folded)),
                ScalarType::U64,
            );
            // The element's index arithmetic cannot fault, so it runs in the ring word: the
            // literal length bounds the round, so round * stride and the group word times the
            // workgroup width stay below 2^63, where the ring word is exact.
            let at = Expr::arith(
                ArithOp::WrapAdd,
                Expr::arith(
                    ArithOp::WrapAdd,
                    Expr::arith(ArithOp::WrapMul, round, expr::lit_u64(stride)),
                    Expr::arith(ArithOp::WrapMul, group, expr::lit_u64(lanes_plan)),
                ),
                lane.clone(),
            );
            (expr::lit_u64(length), count, Size::lit(partials), at)
        };
        let (op, pad_with_first) = match plan.op {
            ReduceOp::Sum | ReduceOp::Mean => (FoldOp::Sum, false),
            ReduceOp::Max => (FoldOp::Max, true),
            ReduceOp::Min => (FoldOp::Min, true),
        };
        let read = |index: Expr| match &source {
            ReductionSource::Parameter(input) => expr::load(Place::Buffer {
                param: input.name.clone(),
                index: Box::new(index),
            }),
            ReductionSource::Computed { .. } => {
                expr::load(expr::scratch_at(REDUCTION_OPERAND, index))
            }
        };
        let valid = expr::and(
            expr::lt(lane, expr::lit_u64(lanes_plan)),
            expr::lt(at.clone(), length.clone()),
        );
        let clamped = expr::select(valid.clone(), at, expr::lit_u64(0));
        let loaded = read(clamped);
        let pad = if pad_with_first {
            read(expr::lit_u64(0))
        } else {
            expr::lit_f32(0.0)
        };
        let element = expr::select(valid, loaded, pad);
        self.state.stmts.push(Stmt::Fold(radix_kir::Fold {
            op,
            ty: ScalarType::F32,
            domain: radix_kir::fold::Domain {
                count: Size::lit(count),
                index: var,
                elem: Box::new(element),
            },
            scope: self.fold_scope(),
            order: FoldOrder::defined(folded),
            result,
        }));
        let total = Expr::Var(result);
        let partial = if plan.op == ReduceOp::Mean {
            // A launch-bound length divides by its extents, rounded nearest-even as the literal
            // `length as f32` divides.
            expr::div(total, expr::convert(length, ScalarType::F32))
        } else {
            total
        };
        let mut stores = vec![Stmt::Store {
            target: Place::Buffer {
                param: output.name.clone(),
                index: Box::new(expr::group_x()),
            },
            value: partial.clone(),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }];
        // Index the typed scratch by group, matching the partial output
        // layout: the tail stage folds these cells in ascending order, the
        // way the host combine folds the output's cells.
        if self.state.stages.tail.is_some() {
            stores.push(Stmt::Store {
                target: expr::scratch_at(REDUCTION_TOTAL, expr::group_x()),
                value: partial,
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            });
        }
        self.state.stmts.push(Stmt::If {
            cond: expr::eq(expr::thread_x(), expr::lit_u32(0)),
            then_block: stores,
            else_block: Vec::new(),
        });
        let launch = Launch::linear(Size::lit(self.fold_lanes(folded)), groups);
        Ok((std::mem::take(&mut self.state.stmts), launch, true))
    }
}

/// The type of the local or parameter `local` of `function`.
fn local_type(function: &radix_mir::MirFunction, local: MirLocalId) -> Option<MirType> {
    function
        .locals
        .iter()
        .find(|entry| entry.id == local)
        .map(|entry| entry.ty)
        .or_else(|| {
            function
                .params
                .iter()
                .find(|param| param.local == local)
                .map(|param| param.ty)
        })
}

/// The input of a transpose or reduction.
struct InBuf {
    name: String,
    cell: Cell,
    count: u64,
}

/// The result of a transpose or reduction.
struct OutBuf {
    name: String,
    cell: Cell,
    count: u64,
}

/// Where a tree reduction's fold reads its source elements.
enum ReductionSource {
    /// A tensor parameter, read where it is (allowing a copy forward).
    Parameter(InBuf),
    /// The scratch a lane stage ahead of the fold wrote: a computed operand.
    Computed {
        cell: Cell,
        count: u64,
        runtime_buffer: Option<String>,
    },
}

fn single(args: &[MirOperand]) -> Result<&MirOperand, LowerError> {
    match args {
        [operand] => Ok(operand),
        _ => Err(internal("a unary tensor operation without one operand")),
    }
}

/// The operands a tail statement reads, when its value kind is one the tail
/// stage lowers: an operand, a unary or a binary.
fn tail_reads(kind: &MirValueKind) -> Option<Vec<&MirOperand>> {
    match kind {
        MirValueKind::Operand(operand) => Some(vec![operand]),
        MirValueKind::Unary { operand, .. } => Some(vec![operand]),
        MirValueKind::Binary { lhs, rhs, .. } => Some(vec![lhs, rhs]),
        _ => None,
    }
}

/// `value`, loaded or passed as a cell of `scalar`, held in `carrier`.
fn widen(value: Expr, scalar: ScalarType, carrier: Carrier) -> Expr {
    if scalar == carrier.scalar() {
        value
    } else {
        Expr::Convert {
            value: Box::new(value),
            to: carrier.scalar(),
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        }
    }
}

#[cfg(test)]
#[path = "tensor_fixture_test.rs"]
mod fixture_tests;
