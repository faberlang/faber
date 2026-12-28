//! Runtime-shape launch geometry and scratch layout for supported device kernel plans.
//!
//! Static `KernelLaunchPlan` dimensions cannot describe a runtime-extent tensor call. This module
//! derives owned `CallGeometry`, ordered `LaunchStages`, and `ScanLayout` records from a borrowed
//! `KernelUnit` plus one shape per resource, including outputs. No MIR type arena, buffer data,
//! or host call-order table is consulted. Entry-naming helpers keep companion-stage suffixes
//! consistent but do not materialize or look up symbols.
//!
//! Callers supply an already admitted, internally consistent plan and correctly ordered resources.
//! Common checks enforce shape-list length, any declared rank, and checked products. Elementwise
//! and empty lane grids admit zero axes; gather, transpose, permute, and scatter-add admit empty
//! output domains. Dense and quantized matmul admit empty output rows, columns, or contractions; shared-input GEMV admits
//! all-empty outputs. Row and causal softmax admit empty outer axes with nonempty reduction axes,
//! as do layer and RMS normalization. RoPE admits an empty row domain after table checks; the
//! dispatcher must also validate bound scalars. Fused batched attention admits zero query rows
//! with nonempty keys, after operand checks in the dispatcher.
//! Ungrouped reduction admits an empty source, and scan has its own shape checks. These are not
//! complete call validators: literal dimensions, output relationships, and plan capacities are
//! checked only where the selected path explicitly does so. A successful result establishes the
//! arithmetic needed by that path, not target hardware support or the existence of an entry point.
//!
//! `geometry_for_call` covers single launches; `launch_stages_for_call` adds whole-grid reduction
//! and scan. Unsupported plans fail closed with `GeometryError` rather than guessed dimensions.
//! Generic block sizing uses the public `generic_1d_workgroup` policy; the ABI converts thread
//! dispatch to workgroup counts by ceiling division. Matmul grids already count tiles and bypass
//! that division. Multi-stage ordering is part of the returned data, not a synchronization action.
//!
//! Derivation changes neither the kernel nor the supplied shapes, allocates only host-side records,
//! emits no diagnostics, and performs no device allocation, submission, file, or process I/O.
//! Consumers must bind scratch, preserve stage order, and check their target's limits. See
//! `types.rs` for static launch construction, `program.rs` for schema consistency, and
//! `kernel_plan` for algorithm admission and partition policies.

use crate::kernel_plan::{
    CollectionKernelPlan, LaneGridAxis, MatMulDims, RowOpDims, RowReductionFacts,
    matmul_class_for_extents,
};
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize, RUNTIME_SHAPED_ELEMENT_COUNT,
    workgroup_count_for_dispatch,
};

use super::types::{GENERIC_1D_MAX_ELEMENTS, KernelUnit, generic_1d_workgroup};

/// Target-neutral geometry of one launch, with axes ordered x, y, z.
///
/// Grid entries count workgroups, not threads. Consumers translate these dimensions to their
/// runtime API and apply target limits; fitting in `u32` alone does not establish hardware support.
/// Public construction does not validate zero dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallGeometry {
    /// Workgroups along each axis, not inclusive maxima. Empty domains can have zero extents;
    /// callers must handle those without assuming a nonempty dispatch.
    pub grid: [u32; 3],
    /// Threads per workgroup along each axis. Nonzero for admitted plans; public construction and
    /// the matmul geometry path do not independently enforce that invariant.
    pub block: [u32; 3],
}

/// Ordered launch geometries needed to execute one call.
///
/// Multi-stage plans require dispatcher-owned scratch shared between stages. The array order is
/// semantic: later stages consume earlier results and must not run before them. This value does
/// not allocate scratch, encode synchronization, or select a target API. `Empty` asks the
/// dispatcher to handle any required host fallback without submitting a launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchStages {
    /// No launch for an empty lane/elementwise domain, gather, scan, topk, or ungrouped
    /// `GridReduce`, transpose, permute, scatter-add, dense and quantized matmul with an empty output or contraction,
    /// shared-input GEMV with all outputs empty, row or causal softmax, log-sum-exp,
    /// layer/RMS normalization, RoPE, or fused batched attention with empty outer axes. The dispatcher stores a
    /// reduction's `coalesce` fallback or a matmul's zero identity itself.
    Empty,
    /// One launch on the selected entry, with no companion stage.
    Single(CallGeometry),
    /// Whole-grid reduction: array index zero produces source partials on the base entry, then
    /// index one combines them on [`grid_reduce_combine_entry`], using the same partials scratch.
    /// The second launch is still required when the first produces only one partial.
    Staged([CallGeometry; 2]),
    /// Scan: local prefixes on the base entry, summaries on [`scan_carries_entry`], then output
    /// application on [`scan_apply_entry`]. Prefix and summary scratch persist across all stages.
    Scan([CallGeometry; 3]),
}

/// Form a whole-grid reduction's combination entry name by appending `_combine`.
///
/// This is a naming convention, not symbol lookup: empty or invalid target identifiers are not
/// rejected or sanitized. The emitter must materialize the companion entry under this name.
#[must_use]
pub fn grid_reduce_combine_entry(entry: &str) -> String {
    format!("{entry}_combine")
}

/// Structured geometry refusal for diagnostic conversion at the caller boundary.
///
/// `code` is the stable identity; argument values provide context, not localized prose to match
/// as an API. Neither constructing this record nor returning it emits a diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeometryError {
    /// Stable issue code (`geometry_*`).
    pub code: &'static str,
    /// Named context arguments in construction order. May be empty, and names vary by failure
    /// site; callers should preserve names rather than infer their meaning from positions.
    pub args: Vec<(&'static str, String)>,
}

/// Common shape-list length validation found a different length from the resource list.
///
/// Its arguments are `expected` (resources) and `actual` (supplied shapes). Scan reports its own
/// length failures through [`GEOMETRY_SHAPE_NOT_COVERED`] instead.
pub const GEOMETRY_SHAPE_COUNT: &str = "geometry_shape_count";
/// A common or plan-specific rank check found a different number of axes.
/// Arguments are the resource-list index `resource` and the `expected`/`actual` axis counts.
pub const GEOMETRY_RANK_MISMATCH: &str = "geometry_rank_mismatch";
/// A common element-count check found a zero axis where emptiness is not admitted.
/// The `resource` argument identifies the resource-list index, not a binding number.
pub const GEOMETRY_ZERO_EXTENT: &str = "geometry_zero_extent";
/// An empty reduction axis has no defined identity for this row operation.
pub const GEOMETRY_EMPTY_REDUCTION_AXIS: &str = "geometry_empty_reduction_axis";
/// An element product, dispatch product, or grid narrowing exceeded its integer range.
/// Context is site-specific (`resource`, `reason`, `extent`, or `grid`) and can be empty.
pub const GEOMETRY_EXTENT_OVERFLOW: &str = "geometry_extent_overflow";
/// The requested geometry API has no route for this algorithmic plan.
/// The `plan` argument names the refused path; a multi-stage plan can still be supported by
/// [`launch_stages_for_call`] after refusal from [`geometry_for_call`].
pub const GEOMETRY_PLAN_NOT_COVERED: &str = "geometry_plan_not_covered";
/// A plan-specific shape, capacity, or index-width constraint could not be satisfied.
/// Context usually carries `reason`; index-width refusals can also report `elements` and `max`.
/// This includes zero-workgroup refusals from the common dispatch-to-grid conversion.
pub const GEOMETRY_SHAPE_NOT_COVERED: &str = "geometry_shape_not_covered";
/// The first-stage grouped scan lane count exceeds the 32-bit addressable lane limit.
/// Arguments are `elements`, `buckets`, `lanes`, and `limit`.
pub const GEOMETRY_SCAN_LANE_COUNT_LIMIT: &str = "geometry_scan_lane_count_limit";

impl GeometryError {
    /// Keep error identity separate from rendered context; no localization or reporting occurs.
    fn new(code: &'static str, args: Vec<(&'static str, String)>) -> Self {
        Self { code, args }
    }
}

/// Validate the call shapes used by the two-stage scatter-add KIR recipe.
///
/// The recipe indexes updates using the ID count and result width, so both
/// paired extents must agree before any device stage is submitted.
///
/// # Errors
/// Returns a reason if the three resource shapes do not match the plan.
pub fn check_scatter_add_shapes(
    plan: &crate::kernel_plan::ScatterAddPlan,
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<(), &'static str> {
    use crate::kernel_plan::PlanDim;
    if unit.resources.len() != 3 || shapes.len() != 3 {
        return Err("scatter-add requires ids, updates and output shapes");
    }
    // Resources are in binding order, and an explicit output may precede
    // inputs. The two operands have distinct ranks, independent of binding order.
    let mut inputs = unit
        .resources
        .iter()
        .zip(shapes)
        .filter_map(|(resource, shape)| {
            (resource.access == MirKernelResourceAccess::Read).then_some(shape.as_slice())
        });
    let mut outputs = unit
        .resources
        .iter()
        .zip(shapes)
        .filter_map(|(resource, shape)| {
            (resource.access == MirKernelResourceAccess::Write).then_some(shape.as_slice())
        });
    let (Some(first), Some(second), None, Some([rows, cols]), None) = (
        inputs.next(),
        inputs.next(),
        inputs.next(),
        outputs.next(),
        outputs.next(),
    ) else {
        return Err("scatter-add requires rank-1 ids and rank-2 updates and output");
    };
    let (ids, updates) = if first.len() == 1 {
        (first, second)
    } else {
        (second, first)
    };
    let ([count], [update_rows, update_cols]) = (ids, updates) else {
        return Err("scatter-add requires rank-1 ids and rank-2 updates and output");
    };
    let agrees = |dim, actual| match dim {
        PlanDim::Literal(expected) => expected == actual,
        PlanDim::Runtime => true,
    };
    if count != update_rows
        || update_cols != cols
        || !agrees(plan.id_count, *count)
        || !agrees(plan.update_rows, *update_rows)
        || !agrees(plan.update_cols, *update_cols)
        || !agrees(plan.result_rows, *rows)
        || !agrees(plan.result_cols, *cols)
    {
        return Err("scatter-add call shapes disagree with each other or the plan");
    }
    Ok(())
}

fn topk_launch_stages(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::TopkPlan,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    let mismatch = |reason: &str| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", reason.to_owned())],
        )
    };
    if unit.resources.len() != shapes.len() || !plan.is_valid() {
        return Err(mismatch("tensor topk resource count or plan invalid"));
    }
    let axis = usize::try_from(plan.axis).map_err(|_| mismatch("tensor topk axis overflow"))?;
    let mut input_shape: Option<&[u64]> = None;
    let mut outputs: Vec<&[u64]> = Vec::new();
    for (resource, shape) in unit.resources.iter().zip(shapes) {
        match resource.access {
            MirKernelResourceAccess::Read => {
                if input_shape.replace(shape.as_slice()).is_some() {
                    return Err(mismatch("tensor topk expects exactly one input resource"));
                }
            }
            MirKernelResourceAccess::Write => outputs.push(shape.as_slice()),
            MirKernelResourceAccess::ReadWrite => {
                return Err(mismatch("tensor topk does not admit read-write resources"));
            }
        }
    }
    let Some(in_shape) = input_shape else {
        return Err(mismatch("tensor topk input resource missing"));
    };
    if outputs.len() != if plan.indices_only { 1 } else { 2 } || in_shape.len() != plan.dims.len() {
        return Err(mismatch(
            "tensor ordering requires one input and matching-rank outputs",
        ));
    }
    for (i, (&actual, &planned)) in in_shape.iter().zip(&plan.dims).enumerate() {
        if let crate::kernel_plan::PlanDim::Literal(expected) = planned
            && actual != expected
        {
            return Err(mismatch("tensor topk input shape disagrees with plan"));
        }
        for out in &outputs {
            if out.len() != in_shape.len() {
                return Err(mismatch("tensor topk output rank mismatch"));
            }
            let expected_out = if i == axis {
                match plan.selection {
                    radix_mir::abi::recipe_shape::TopkSelection::Fixed(k) => k,
                    radix_mir::abi::recipe_shape::TopkSelection::FullAxis => actual,
                }
            } else {
                actual
            };
            if out[i] != expected_out {
                return Err(mismatch("tensor topk output shape disagrees with plan"));
            }
        }
    }
    if matches!(
        plan.selection,
        radix_mir::abi::recipe_shape::TopkSelection::FullAxis
    ) && matches!(plan.dims[axis], crate::kernel_plan::PlanDim::Runtime)
        && in_shape[axis] > u64::from(u32::MAX)
    {
        return Err(GeometryError::new(
            GEOMETRY_EXTENT_OVERFLOW,
            vec![(
                "reason",
                "tensor argsort runtime axis exceeds u32 extent ABI".to_owned(),
            )],
        ));
    }
    if matches!(
        plan.selection,
        radix_mir::abi::recipe_shape::TopkSelection::Fixed(0)
    ) || matches!(
        plan.selection,
        radix_mir::abi::recipe_shape::TopkSelection::FullAxis
    ) && in_shape[axis] == 0
        || in_shape
            .iter()
            .enumerate()
            .any(|(i, &dim)| i != axis && dim == 0)
    {
        return Ok(LaunchStages::Empty);
    }
    let mut slices = 1_u64;
    for (i, &dim) in in_shape.iter().enumerate() {
        if i != axis {
            slices = slices.checked_mul(dim).ok_or_else(|| {
                GeometryError::new(
                    GEOMETRY_EXTENT_OVERFLOW,
                    vec![("reason", "tensor topk slice count overflows u64".to_owned())],
                )
            })?;
        }
    }
    let grid_x = u32::try_from(slices).map_err(|_| {
        GeometryError::new(
            GEOMETRY_EXTENT_OVERFLOW,
            vec![(
                "reason",
                "tensor topk slice count exceeds u32 grid".to_owned(),
            )],
        )
    })?;
    Ok(LaunchStages::Single(CallGeometry {
        grid: [grid_x, 1, 1],
        block: [1, 1, 1],
    }))
}

fn topk_geometry(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::TopkPlan,
    shapes: &[Vec<u64>],
) -> Result<CallGeometry, GeometryError> {
    match topk_launch_stages(unit, plan, shapes)? {
        LaunchStages::Single(geometry) => Ok(geometry),
        LaunchStages::Empty => Err(GeometryError::new(
            GEOMETRY_ZERO_EXTENT,
            vec![(
                "reason",
                "tensor topk with zero output volume uses LaunchStages::Empty".to_owned(),
            )],
        )),
        _ => Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "unexpected tensor topk launch stage".to_owned())],
        )),
    }
}

/// Compute one supported plan's launch geometry from actual resource shapes.
///
/// Supply one vector of element extents per `unit.resources` entry, including outputs; scalar
/// kernel arguments are not entries in this list. An empty axis vector has product one. When a
/// resource carries a declared shape, only its rank is compared, not its literal dimensions or
/// static flattened count. Shapes are otherwise used as runtime facts.
///
/// Elementwise, gather, and unbatched row softmax use the first non-read resource's element count.
/// Lane grids use the plan's named source; transpose uses the first strictly read-only resource;
/// single-lane plans use one thread. A lane grid with a nested reduce instead launches one
/// cooperative workgroup per outer-coordinate element at the plan's lane width. Tree reduction
/// uses the plan's partial count and workgroup, independent of the call's source count. Other
/// plans without an explicit route are refused.
///
/// Matmul expects its two operand shapes first and returns tile counts, not thread counts.
/// Causal softmax validates its rank-2 input/output shape and uses one workgroup per row only for
/// an admitted literal row body. Stored dispatch dimensions are never reused. `LayerNormalization`
/// always uses its flat output-element domain; its body is per-element or internally row-mapped,
/// not a cooperative workgroup reduction.
/// For `RmsNormalization`, the stored workgroup size distinguishes the generic body from its
/// cooperative row-reduction body; grids are still derived from call-site shapes. The caller must
/// establish all remaining call/plan relationships, including buffer sizes and output-shape
/// correctness. This function does not call the plan's structural `validate` method. Use
/// [`launch_stages_for_call`] for reductions/scans requiring companion launches; a tree-reduction
/// geometry only covers its partial-producing pass. `AxisReduction` is also refused: its
/// defined fold can require operand, reduction, and tail stages rather than one launch.
///
/// # Errors
///
/// Returns [`GeometryError`] for shape-count or declared-rank mismatch, unsupported zero extents, overflowing
/// products/grids, missing domain resources, unsupported plans (including `GridReduce` and `Scan`
/// in this single-launch API), or a covered plan's incompatible operand/index-width facts.
/// Common shape checks run before plan selection, so a malformed shape can mask an unsupported
/// plan error.
pub fn geometry_for_call(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<CallGeometry, GeometryError> {
    let empty_transpose = matches!(&unit.plan, CollectionKernelPlan::Transpose(_))
        && shapes.iter().any(|shape| shape.contains(&0));
    if empty_transpose && (shapes.len() != 2 || unit.resources.len() != 2) {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "empty runtime transpose requires input and output".to_owned(),
            )],
        ));
    }
    let counts = if matches!(
        unit.plan,
        CollectionKernelPlan::Elementwise | CollectionKernelPlan::LaneGrid { .. }
    ) || empty_transpose
        || matches!(
            unit.plan,
            CollectionKernelPlan::Permute(_) | CollectionKernelPlan::LogSumExp(_)
        ) {
        element_counts_allowing_empty(unit, shapes, None, true)?
    } else {
        element_counts(unit, shapes)?
    };
    match &unit.plan {
        // Elementwise launches one thread per output element. The gather body
        // is one thread per output row element, so its launch is the output
        // element count from the call-site shape too. The plan's own `T`/`D`
        // facts may be runtime and are not read here.
        CollectionKernelPlan::Elementwise => {
            validate_elementwise_call_shapes(unit, shapes)?;
            generic_1d(unit, output_count(unit, &counts)?)
        }
        CollectionKernelPlan::LogSumExp(plan) => {
            let mismatch = || {
                GeometryError::new(
                    GEOMETRY_SHAPE_NOT_COVERED,
                    vec![(
                        "reason",
                        "logsumexp resources disagree with the checked axis and shapes".to_owned(),
                    )],
                )
            };
            let (rows, _) = plan.counts().ok_or_else(mismatch)?;
            let axis = usize::try_from(plan.axis).map_err(|_| mismatch())?;
            let mut reduced = plan.dims.clone();
            reduced.remove(axis);
            let mut full_inputs = 0;
            let mut upstreams = 0;
            let mut outputs = 0;
            for (resource, shape) in unit.resources.iter().zip(shapes) {
                match resource.access {
                    MirKernelResourceAccess::Read if *shape == plan.dims => full_inputs += 1,
                    MirKernelResourceAccess::Read if *shape == reduced && plan.vjp => {
                        upstreams += 1
                    }
                    MirKernelResourceAccess::Write
                        if shape == if plan.vjp { &plan.dims } else { &reduced } =>
                    {
                        outputs += 1
                    }
                    _ => return Err(mismatch()),
                }
            }
            if (full_inputs, upstreams, outputs) != (1, usize::from(plan.vjp), 1) {
                return Err(mismatch());
            }
            Ok(CallGeometry {
                grid: [rows, 1, 1],
                block: [1, 1, 1],
            })
        }
        CollectionKernelPlan::Topk(plan) => topk_geometry(unit, plan, shapes),
        CollectionKernelPlan::Gather(_) => generic_1d(unit, output_count(unit, &counts)?),
        CollectionKernelPlan::RowSoftmax(softmax) if softmax.batched.is_none() => {
            generic_1d(unit, output_count(unit, &counts)?)
        }
        CollectionKernelPlan::CausalMaskedSoftmax(plan) => {
            causal_softmax_geometry(unit, plan, shapes, &counts)
        }
        CollectionKernelPlan::LayerNormalization(_) => {
            // The Metal body is per-element or serially row-mapped; neither body assigns a row to
            // a cooperative workgroup, so even a stale 32-lane signature uses the flat domain.
            generic_1d(unit, output_count(unit, &counts)?)
        }
        CollectionKernelPlan::RmsNormalization(plan) => rms_normalization_geometry(
            unit,
            plan.dims,
            (plan.width > 0).then_some(plan.width),
            shapes,
            &counts,
            crate::kernel_plan::rmsnorm_row_reduction_admission,
            "RMS norm",
        ),
        CollectionKernelPlan::GridReduce { .. } => Err(GeometryError::new(
            GEOMETRY_PLAN_NOT_COVERED,
            vec![(
                "plan",
                "GridReduce (two stages: use launch_stages_for_call)".to_owned(),
            )],
        )),
        // This describes the partial-producing pass, not a complete multi-partial reduction.
        // Geometry alone cannot supply the combination step; the consumer must handle or refuse it.
        CollectionKernelPlan::TreeReduction(reduction) => {
            // One workgroup per partial: the dispatch is the thread count, so
            // the shared `ceil(dispatch / workgroup)` rule yields exactly
            // `partials` workgroups.
            let dispatch = reduction
                .partials
                .checked_mul(u64::from(reduction.workgroup_x))
                .ok_or_else(|| {
                    GeometryError::new(
                        GEOMETRY_EXTENT_OVERFLOW,
                        vec![("reason", "reduction dispatch overflows".to_owned())],
                    )
                })?;
            finish(
                MirKernelDispatchSize {
                    x: dispatch,
                    y: 1,
                    z: 1,
                },
                MirWorkgroupSize {
                    x: reduction.workgroup_x,
                    y: 1,
                    z: 1,
                },
            )
        }
        CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup,
            group_outer_axes,
            head_axes,
        } => {
            let Some(source_resource) = *source_resource else {
                if head_axes.is_empty()
                    || head_axes.len() != usize::from(*rank)
                    || nested_workgroup.is_some()
                    || group_outer_axes.is_some()
                {
                    return Err(GeometryError::new(
                        GEOMETRY_SHAPE_NOT_COVERED,
                        vec![(
                            "reason",
                            "source-free lane requires a nonempty head domain".to_owned(),
                        )],
                    ));
                }
                let elements = lane_head_elements(head_axes, shapes)?;
                return refuse_nonempty_lane_with_empty_resource(
                    generic_1d(unit, elements)?,
                    shapes,
                );
            };
            // The lowering-carried source resource defines the lane domain; choosing the first
            // read or written buffer instead can dispatch the wrong number of lanes.
            let Some(shape) = shapes.get(source_resource) else {
                return Err(GeometryError::new(
                    GEOMETRY_SHAPE_NOT_COVERED,
                    vec![("reason", "lane source resource out of range".to_owned())],
                ));
            };
            if shape.len() != usize::from(*rank) {
                return Err(rank_mismatch(
                    source_resource,
                    usize::from(*rank),
                    shape.len(),
                ));
            }
            if let Some(workgroup) = nested_workgroup {
                // Nested `thread` reduce: one workgroup per outer-coordinate element, whose lanes
                // stride the inner extent in chunks of the width. The dispatch is the thread
                // count, so the shared ceil rule lands on exactly one workgroup per coordinate;
                // unlike the generic policy there is no tail to guard, because every coordinate
                // owns a whole workgroup.
                let geometry = cooperative_outer_geometry(
                    source_resource,
                    shape,
                    usize::from(*rank),
                    *workgroup,
                    "nested reduce dispatch overflows",
                )?;
                return refuse_nonempty_lane_with_empty_resource(geometry, shapes);
            }
            if let Some(outer_axes) = group_outer_axes {
                // Authored `thread group`: one workgroup per group coordinate of the full
                // source shape at the grid reduce width. The dispatch is the thread count
                // (workgroups × width), while the KIR group count stays the outer product;
                // Cranelift executes each workgroup as one thread.
                let geometry = cooperative_outer_geometry(
                    source_resource,
                    shape,
                    usize::from(*outer_axes),
                    crate::kernel_plan::GRID_REDUCE_WORKGROUP,
                    "group dispatch overflows",
                )?;
                return refuse_nonempty_lane_with_empty_resource(geometry, shapes);
            }
            let elements = if head_axes.is_empty() {
                counts[source_resource]
            } else {
                lane_head_elements(head_axes, shapes)?
            };
            let geometry = generic_1d(unit, elements)?;
            refuse_nonempty_lane_with_empty_resource(geometry, shapes)
        }
        // One thread, one group: the body is sequential. The call-site shapes
        // do not shape the launch.
        CollectionKernelPlan::SingleLane => finish(
            MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            MirWorkgroupSize { x: 1, y: 1, z: 1 },
        ),
        CollectionKernelPlan::SharedInputGemv(plan) => {
            if !plan.is_valid() {
                return Err(GeometryError::new(
                    GEOMETRY_SHAPE_NOT_COVERED,
                    vec![("reason", "invalid shared-input GEMV plan".to_owned())],
                ));
            }
            let check = |binding: u32, expected: &[u64]| {
                let position = unit
                    .resources
                    .iter()
                    .position(|r| r.binding.binding == binding);
                if position
                    .and_then(|i| shapes.get(i))
                    .is_some_and(|s| s == expected)
                {
                    Ok(())
                } else {
                    Err(GeometryError::new(
                        GEOMETRY_SHAPE_NOT_COVERED,
                        vec![
                            ("binding", binding.to_string()),
                            ("expected", format!("{expected:?}")),
                        ],
                    ))
                }
            };
            check(plan.input, &[plan.width])?;
            for p in &plan.products {
                check(p.weight, &[p.rows, plan.width])?;
                check(p.output, &[p.rows])?;
            }
            Ok(CallGeometry {
                grid: [
                    1,
                    u32::try_from(
                        plan.tiles_for_rows(
                            if unit.launch.workgroup == (MirWorkgroupSize { x: 16, y: 4, z: 1 }) {
                                4
                            } else {
                                8
                            },
                        )
                        .ok_or_else(|| GeometryError::new(GEOMETRY_EXTENT_OVERFLOW, Vec::new()))?,
                    )
                    .map_err(|_| GeometryError::new(GEOMETRY_EXTENT_OVERFLOW, Vec::new()))?,
                    1,
                ],
                block: if unit.launch.workgroup == (MirWorkgroupSize { x: 16, y: 4, z: 1 }) {
                    [16, 4, 1]
                } else {
                    [8, 8, 1]
                },
            })
        }
        CollectionKernelPlan::TiledMatMul(matmul) => {
            let mut geometry = tiled_matmul(matmul, shapes)?;
            // A target may retile a literal direct GEMV without changing its
            // canonical recipe. Keep the 64-lane K split, and derive the
            // row grid from the effective launch rather than the square tile.
            if unit.launch.workgroup == (MirWorkgroupSize { x: 16, y: 4, z: 1 })
                && matches!(matmul.dims, MatMulDims::Literal { .. })
                && matmul.batch == 1
                && matmul.right_view.is_none()
                && matmul.m > 1
                && matmul.k > 1
                && matmul.n == 1
            {
                let extents = matmul_extents(&matmul_operand_shapes(matmul, shapes))?;
                if extents.m != matmul.m || extents.k != matmul.k || extents.n != 1 {
                    return Err(GeometryError::new(GEOMETRY_SHAPE_NOT_COVERED, Vec::new()));
                }
                geometry.grid[1] = u32::try_from(extents.m.div_ceil(4))
                    .map_err(|_| GeometryError::new(GEOMETRY_EXTENT_OVERFLOW, Vec::new()))?;
                geometry.block = [16, 4, 1];
            }
            Ok(geometry)
        }
        CollectionKernelPlan::Permute(plan) => {
            plan_validate_permute(unit, plan, shapes, &counts)?;
            finish(
                MirKernelDispatchSize {
                    x: plan.elements,
                    y: 1,
                    z: 1,
                },
                MirWorkgroupSize {
                    x: plan.workgroup,
                    y: 1,
                    z: 1,
                },
            )
        }
        CollectionKernelPlan::Transpose(transpose) => {
            if transpose.dispatch_x == RUNTIME_SHAPED_ELEMENT_COUNT || empty_transpose {
                if empty_transpose {
                    unit.plan.validate().map_err(|_| {
                        GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![("reason", "invalid transpose plan".to_owned())],
                        )
                    })?;
                }
                let input_index = unit
                    .resources
                    .iter()
                    .position(|resource| resource.access == MirKernelResourceAccess::Read)
                    .ok_or_else(|| {
                        GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![("reason", "runtime transpose has no input".to_owned())],
                        )
                    })?;
                let output_index = unit
                    .resources
                    .iter()
                    .position(|resource| resource.access != MirKernelResourceAccess::Read)
                    .ok_or_else(|| {
                        GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![("reason", "runtime transpose has no output".to_owned())],
                        )
                    })?;
                let input_shape = &shapes[input_index];
                let output_shape = &shapes[output_index];
                if empty_transpose
                    && unit.resources[input_index].version.element_ty
                        != unit.resources[output_index].version.element_ty
                {
                    return Err(GeometryError::new(
                        GEOMETRY_SHAPE_NOT_COVERED,
                        vec![("reason", "transpose element types differ".to_owned())],
                    ));
                }
                if !(2..=4).contains(&input_shape.len())
                    || (input_shape.len() == 2) != transpose.batched.is_none()
                {
                    return Err(GeometryError::new(
                        GEOMETRY_SHAPE_NOT_COVERED,
                        vec![(
                            "reason",
                            "runtime transpose rank does not match its plan".to_owned(),
                        )],
                    ));
                }
                if transpose.dispatch_x != RUNTIME_SHAPED_ELEMENT_COUNT {
                    let last = input_shape.len() - 1;
                    let batch = input_shape[..last - 1]
                        .iter()
                        .try_fold(1_u64, |a, &b| a.checked_mul(b));
                    if input_shape[last - 1] != transpose.m
                        || input_shape[last] != transpose.n
                        || transpose
                            .batched
                            .is_some_and(|expected| batch != Some(expected))
                    {
                        return Err(GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![(
                                "reason",
                                "transpose input shape disagrees with plan".to_owned(),
                            )],
                        ));
                    }
                }
                let mut expected_output = input_shape.clone();
                let last = expected_output.len() - 1;
                expected_output.swap(last - 1, last);
                if output_shape != &expected_output {
                    return Err(GeometryError::new(
                        GEOMETRY_SHAPE_NOT_COVERED,
                        vec![(
                            "reason",
                            "runtime transpose input and output shapes differ".to_owned(),
                        )],
                    ));
                }
            }
            let input = first_input(unit, &counts)?;
            let workgroup = MirWorkgroupSize {
                x: transpose.workgroup_x,
                y: 1,
                z: 1,
            };
            finish(
                MirKernelDispatchSize {
                    x: input,
                    y: 1,
                    z: 1,
                },
                workgroup,
            )
        }
        other => Err(GeometryError::new(
            GEOMETRY_PLAN_NOT_COVERED,
            vec![("plan", plan_name(other).to_owned())],
        )),
    }
}

fn plan_validate_permute(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::PermutePlan,
    shapes: &[Vec<u64>],
    counts: &[u64],
) -> Result<(), GeometryError> {
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "permute resources disagree with plan".to_owned())],
        )
    };
    CollectionKernelPlan::Permute(plan.clone())
        .validate()
        .map_err(|_| fail())?;
    let input = unit
        .resources
        .iter()
        .position(|r| r.access == MirKernelResourceAccess::Read)
        .ok_or_else(fail)?;
    let output = unit
        .resources
        .iter()
        .position(|r| r.access == MirKernelResourceAccess::Write)
        .ok_or_else(fail)?;
    let expected: Vec<_> = plan
        .map
        .iter()
        .map(|&axis| plan.dims[axis as usize])
        .collect();
    if unit.resources.len() != 2
        || unit.launch.workgroup
            != (MirWorkgroupSize {
                x: plan.workgroup,
                y: 1,
                z: 1,
            })
        || unit.resources[input].binding == unit.resources[output].binding
        || unit.resources[input].buffer.id == unit.resources[output].buffer.id
        || shapes[input] != plan.dims
        || shapes[output] != expected
        || counts[input] != plan.elements
        || counts[output] != plan.elements
        || unit.resources[input].version.element_ty != unit.resources[output].version.element_ty
    {
        return Err(fail());
    }
    Ok(())
}

/// Derive causal-softmax geometry from the validated matrix dimensions and selected body.
/// Literal plans admitted for row reduction use one 32-lane workgroup per row. Runtime plans and
/// shapes that do not meet that admission retain the flat one-thread-per-element domain (the
/// run-time emitter maps rows onto SIMD groups inside it). A run-time call may be rank 2-4.
fn causal_softmax_geometry(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::CausalMaskedSoftmaxPlan,
    shapes: &[Vec<u64>],
    counts: &[u64],
) -> Result<CallGeometry, GeometryError> {
    let count = output_count(unit, counts)?;
    let uncovered = |reason: &str| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", reason.to_owned())],
        )
    };
    let input_index = unit
        .resources
        .iter()
        .position(|resource| resource.access == MirKernelResourceAccess::Read)
        .ok_or_else(|| uncovered("causal softmax has no input resource"))?;
    let output_index = unit
        .resources
        .iter()
        .position(|resource| resource.access != MirKernelResourceAccess::Read)
        .ok_or_else(|| uncovered("causal softmax has no output resource"))?;
    let input_shape = &shapes[input_index];
    let output_shape = &shapes[output_index];
    // A literal plan is one rank-2 score matrix. A run-time plan may carry
    // leading head axes (ranks 3-4), folded into rows by its flat body.
    let runtime = matches!(plan.dims, RowOpDims::Runtime { .. });
    for (index, shape) in [(input_index, input_shape), (output_index, output_shape)] {
        let admitted = if runtime {
            (2..=4).contains(&shape.len())
        } else {
            shape.len() == 2
        };
        if !admitted {
            return Err(rank_mismatch(index, 2, shape.len()));
        }
    }
    if input_shape != output_shape {
        return Err(uncovered("causal softmax input and output shapes differ"));
    }
    if let RowOpDims::Literal { rows, width } = plan.dims {
        let planned_shape = [rows, width];
        if rows != plan.rows
            || width != plan.cols
            || input_shape.as_slice() != planned_shape.as_slice()
        {
            return Err(uncovered("causal softmax call shape differs from its plan"));
        }
    }

    let row_workgroup = MirWorkgroupSize {
        x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
        y: 1,
        z: 1,
    };
    let RowOpDims::Literal { rows, width } = plan.dims else {
        return generic_1d(unit, count);
    };
    if unit.launch.workgroup != row_workgroup
        || crate::kernel_plan::causal_softmax_row_reduction_admission(rows, width).is_none()
    {
        return generic_1d(unit, count);
    }
    finish(
        MirKernelDispatchSize {
            x: rows
                .checked_mul(u64::from(row_workgroup.x))
                .ok_or_else(|| {
                    GeometryError::new(
                        GEOMETRY_EXTENT_OVERFLOW,
                        vec![("reason", "causal softmax row dispatch overflows".to_owned())],
                    )
                })?,
            y: 1,
            z: 1,
        },
        row_workgroup,
    )
}

/// Derive RMS-normalization geometry from call-site row dimensions while honoring the selected
/// body. A 32-thread workgroup marks the cooperative one-group-per-row body; all other admitted
/// signatures retain the generic flattened launch. Dispatch is recomputed from the runtime output
/// shape rather than copied from the stored launch descriptor.
fn rms_normalization_geometry(
    unit: &KernelUnit,
    dims: RowOpDims,
    planned_width: Option<u64>,
    shapes: &[Vec<u64>],
    counts: &[u64],
    admission: fn(u64, u64) -> Option<RowReductionFacts>,
    name: &str,
) -> Result<CallGeometry, GeometryError> {
    let count = output_count(unit, counts)?;
    let row_workgroup = MirWorkgroupSize {
        x: crate::kernel_plan::ROW_REDUCTION_WORKGROUP_X,
        y: 1,
        z: 1,
    };
    if unit.launch.workgroup != row_workgroup {
        return generic_1d(unit, count);
    }
    let output_index = unit
        .resources
        .iter()
        .position(|resource| resource.access != MirKernelResourceAccess::Read)
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", format!("{name} has no output resource"))],
            )
        })?;
    let shape = &shapes[output_index];
    let Some(&width) = shape.last() else {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", format!("{name} output has no row axis"))],
        ));
    };
    if count % width != 0 {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", format!("{name} output is not whole rows"))],
        ));
    }
    let rows = count / width;
    if admission(rows, width).is_none_or(|facts| facts.workgroup_x != row_workgroup.x) {
        // A stale or externally supplied row workgroup does not force a body the actual shape
        // cannot use; retain the generic flat launch whenever admission fails.
        return generic_1d(unit, count);
    }
    if let RowOpDims::Literal {
        rows: planned_rows,
        width: planned_row_width,
    } = dims
        && (planned_rows != rows || planned_row_width != width)
    {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                format!("{name} call shape disagrees with its plan"),
            )],
        ));
    }
    if planned_width.is_some_and(|planned_width| planned_width != width) {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                format!("{name} call width disagrees with its plan"),
            )],
        ));
    }
    let dispatch_x = rows
        .checked_mul(u64::from(row_workgroup.x))
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("reason", format!("{name} row dispatch overflows"))],
            )
        })?;
    finish(
        MirKernelDispatchSize {
            x: dispatch_x,
            y: 1,
            z: 1,
        },
        row_workgroup,
    )
}

/// Check the call-time relation for runtime-shaped elementwise operands before deriving a launch.
///
/// Runtime-shaped buffers carry their actual dimensions through the extent ABI, while their
/// declared shapes are intentionally absent from `KernelUnit`. Equal shapes and scalar/[1]
/// broadcasts are admitted, as is the single rank extension `[D] -> [B,D]` when the actual
/// trailing widths agree. Static elementwise plans are also checked when a shape is empty.
/// Scalar results have no elementwise output domain to compare.
fn validate_elementwise_call_shapes(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<(), GeometryError> {
    if !shapes.iter().any(|shape| shape.contains(&0))
        && !unit
            .resources
            .iter()
            .any(|resource| resource.version.element_count == RUNTIME_SHAPED_ELEMENT_COUNT)
    {
        return Ok(());
    }
    let Some(output_index) = unit
        .resources
        .iter()
        .position(|resource| resource.access != MirKernelResourceAccess::Read)
    else {
        // A scalar/tuple result may have no device tensor output slot. In that case there is no
        // output shape law to check; output_count below still selects the launch domain where one
        // is required.
        return Ok(());
    };
    let output = shapes.get(output_index).ok_or_else(|| {
        GeometryError::new(
            GEOMETRY_SHAPE_COUNT,
            vec![("resource", output_index.to_string())],
        )
    })?;
    if output.is_empty() {
        if shapes.iter().any(|shape| shape.contains(&0)) {
            return Err(GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![(
                    "reason",
                    "empty operand has a scalar output domain".to_owned(),
                )],
            ));
        }
        return Ok(());
    }
    let mismatch = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "elementwise runtime operand shape does not match the output or admitted broadcast relation".to_owned(),
            )],
        )
    };
    for (index, resource) in unit.resources.iter().enumerate() {
        if resource.access != MirKernelResourceAccess::Read {
            if shapes.iter().any(|shape| shape.contains(&0)) && shapes.get(index) != Some(output) {
                return Err(mismatch());
            }
            continue;
        }
        let input = shapes.get(index).ok_or_else(|| {
            GeometryError::new(GEOMETRY_SHAPE_COUNT, vec![("resource", index.to_string())])
        })?;
        if input == output || input.is_empty() || input.as_slice() == [1] {
            continue;
        }
        if output.len() == input.len() + 1 && input == &output[1..] {
            continue;
        }
        return Err(mismatch());
    }
    Ok(())
}

/// Checked per-resource products for the single-launch path; no resource may be empty.
/// Rank is checked only when the resource carries a declared shape.
fn element_counts(unit: &KernelUnit, shapes: &[Vec<u64>]) -> Result<Vec<u64>, GeometryError> {
    element_counts_allowing_empty(unit, shapes, None, false)
}

/// Check shape-list length and any declared ranks, then compute flattened element counts.
///
/// `empty` names one resource allowed to contain a zero extent; `allow_all_empty` admits all.
/// The former skips multiplication for an empty reduction source; the latter checks prefixes
/// in axis order, including those preceding an empty axis.
/// Declared literal extents and flattened static counts are deliberately not compared here.
fn element_counts_allowing_empty(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
    empty: Option<usize>,
    allow_all_empty: bool,
) -> Result<Vec<u64>, GeometryError> {
    if shapes.len() != unit.resources.len() {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_COUNT,
            vec![
                ("expected", unit.resources.len().to_string()),
                ("actual", shapes.len().to_string()),
            ],
        ));
    }
    let mut counts = Vec::with_capacity(shapes.len());
    for (index, (resource, shape)) in unit.resources.iter().zip(shapes).enumerate() {
        if let Some(declared) = &resource.version.shape
            && declared.len() != shape.len()
        {
            return Err(rank_mismatch(index, declared.len(), shape.len()));
        }
        counts.push(if allow_all_empty {
            shape.iter().try_fold(1_u64, |count, &extent| {
                count.checked_mul(extent).ok_or_else(|| {
                    GeometryError::new(
                        GEOMETRY_EXTENT_OVERFLOW,
                        vec![("resource", index.to_string())],
                    )
                })
            })?
        } else if empty == Some(index) && shape.contains(&0) {
            0
        } else {
            element_count(index, shape)?
        });
    }
    Ok(counts)
}

/// Validate the operand and result laws before skipping an empty dense matmul domain.
fn empty_dense_matmul(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::MatMulPlan,
    shapes: &[Vec<u64>],
) -> Result<bool, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty matmul call".to_owned())],
        )
    };
    if unit.resources.len() != 3
        || unit.resources[0].access != MirKernelResourceAccess::Read
        || unit.resources[1].access != MirKernelResourceAccess::Read
        || unit.resources[2].access != MirKernelResourceAccess::Write
    {
        return Err(fail());
    }
    unit.plan.validate().map_err(|_| fail())?;
    if unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || unit
            .resources
            .iter()
            .zip(&counts)
            .any(|(resource, &count)| {
                resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                    && resource.version.element_count != count
            })
        || unit.resources.iter().zip(shapes).any(|(resource, shape)| {
            resource
                .version
                .shape
                .as_ref()
                .is_some_and(|declared| declared != shape)
        })
    {
        return Err(fail());
    }
    if plan
        .right_view
        .as_ref()
        .is_some_and(|view| shapes[1] != view.backing_dims)
    {
        return Err(fail());
    }
    let logical = matmul_operand_shapes(plan, shapes);
    let left = &logical[0];
    let right = &logical[1];
    if !(2..=4).contains(&left.len()) {
        return Err(fail());
    }
    let (left_batch, left_tail) = left.split_at(left.len() - 2);
    let (m, k) = (left_tail[0], left_tail[1]);
    let (right_batch, right_k, n) = match right.as_slice() {
        [right_k] if left.len() == 2 => (&[][..], *right_k, 1),
        _ if (2..=4).contains(&right.len()) => {
            let (batch, tail) = right.split_at(right.len() - 2);
            (batch, tail[0], tail[1])
        }
        _ => return Err(fail()),
    };
    let (result_batch, shared_batch) = if left_batch.len() >= right_batch.len() {
        (left_batch, right_batch)
    } else {
        (right_batch, left_batch)
    };
    if k != right_k || !result_batch.starts_with(shared_batch) {
        return Err(fail());
    }
    let mut output = result_batch.to_vec();
    output.push(m);
    if right.len() != 1 {
        output.push(n);
    }
    if output != shapes[2] {
        return Err(fail());
    }
    if let MatMulDims::Literal {
        m: expected_m,
        k: expected_k,
        n: expected_n,
    } = plan.dims
    {
        let product = |axes: &[u64]| axes.iter().try_fold(1_u64, |a, &b| a.checked_mul(b));
        if (m, k, n) != (expected_m, expected_k, expected_n)
            || (m, k, n) != (plan.m, plan.k, plan.n)
            || (m != 0
                && k != 0
                && n != 0
                && (product(result_batch) != Some(plan.batch)
                    || product(right_batch) != Some(plan.right_batch)))
        {
            return Err(fail());
        }
    }
    Ok(counts[2] == 0 || k == 0)
}

/// Validate the literal packed product before suppressing an empty launch.
fn empty_quantized_matmul(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::QuantizedMatMulPlan,
    shapes: &[Vec<u64>],
) -> Result<bool, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty quantized matmul call".to_owned())],
        )
    };
    if unit.resources.len() != 3
        || unit.resources[0].access != MirKernelResourceAccess::Read
        || unit.resources[1].access != MirKernelResourceAccess::Read
        || unit.resources[2].access != MirKernelResourceAccess::Write
        || unit.plan.validate().is_err()
        || unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || !plan
            .k
            .is_multiple_of(u64::from(plan.layout.block_elements()))
        || unit
            .resources
            .iter()
            .zip(&counts)
            .any(|(resource, &count)| {
                resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                    && resource.version.element_count != count
            })
        || unit.resources.iter().zip(shapes).any(|(resource, shape)| {
            resource
                .version
                .shape
                .as_ref()
                .is_some_and(|declared| declared != shape)
        })
        || shapes[0] != [plan.m, plan.k]
        || shapes[1] != [plan.k, plan.n]
        || shapes[2] != [plan.m, plan.n]
    {
        return Err(fail());
    }
    Ok(plan.m == 0 || plan.n == 0 || plan.k == 0)
}

// Grouped matmul has a shared left matrix and one output matrix per expert.
fn empty_grouped_matmul(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::GroupedMatMulPlan,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty grouped matmul call".to_owned())],
        )
    };
    if unit.resources.len() != 3
        || unit.resources[0].access != MirKernelResourceAccess::Read
        || unit.resources[1].access != MirKernelResourceAccess::Read
        || unit.resources[2].access != MirKernelResourceAccess::Write
        || unit.plan.validate().is_err()
        || unit.launch.workgroup.x != plan.tile
        || unit.launch.workgroup.y != plan.tile
        || unit.launch.workgroup.z == 0
        || !plan
            .k
            .is_multiple_of(u64::from(plan.layout.block_elements()))
        || unit
            .resources
            .iter()
            .zip(shapes)
            .zip(&counts)
            .any(|((resource, shape), &count)| {
                resource
                    .version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
                    || (resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                        && resource.version.element_count != count)
            })
        || shapes[0] != [plan.m, plan.k]
        || shapes[1] != [plan.groups, plan.k, plan.n]
        || shapes[2] != [plan.groups, plan.m, plan.n]
    {
        return Err(fail());
    }
    Ok(LaunchStages::Empty)
}

// Validate the sequence resource laws before dropping an empty SSM call.
fn empty_ssm(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
    conv: bool,
    length: u64,
    width: u64,
    kernel_width: u64,
) -> Result<LaunchStages, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty SSM call".to_owned())],
        )
    };
    let output = if conv { 2 } else { 1 };
    if unit.resources.len() != output + 1
        || unit.plan.validate().is_err()
        || unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || unit.resources[..output]
            .iter()
            .any(|r| r.access != MirKernelResourceAccess::Read)
        || unit.resources[output].access != MirKernelResourceAccess::Write
        || unit
            .resources
            .iter()
            .zip(shapes)
            .zip(&counts)
            .any(|((r, shape), &count)| {
                r.version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
                    || (r.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                        && r.version.element_count != count)
            })
        || shapes[0] != [length, width]
        || shapes[output] != [length, width]
        || (conv
            && (shapes[1].first() != Some(&kernel_width)
                || unit.resources[1].version.shape.is_none()))
    {
        return Err(fail());
    }
    Ok(LaunchStages::Empty)
}

// Validate empty attention shapes before returning an empty launch. Cursor and
// scalar encodings remain the dispatcher's responsibility.
fn empty_attention(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::BatchedAttentionPlan,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty attention call".to_owned())],
        )
    };
    unit.plan.validate().map_err(|_| fail())?;
    if unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || unit
            .resources
            .iter()
            .zip(shapes)
            .zip(&counts)
            .any(|((resource, shape), &count)| {
                resource
                    .version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
                    || (resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                        && resource.version.element_count != count)
            })
    {
        return Err(fail());
    }
    use crate::kernel_plan::BatchedAttentionKind;
    if plan.kind != BatchedAttentionKind::ContextSequenceMajor {
        let expected = match plan.kind {
            BatchedAttentionKind::ProjectionQ => {
                vec![plan.kv_heads, plan.q_per_kv, 0, plan.head_dim]
            }
            BatchedAttentionKind::ProjectionK | BatchedAttentionKind::ProjectionV => {
                vec![plan.kv_heads, 0, plan.head_dim]
            }
            BatchedAttentionKind::Scores | BatchedAttentionKind::Softmax => {
                vec![plan.kv_heads, plan.q_per_kv, 0, 0]
            }
            BatchedAttentionKind::ContextSequenceMajor => return Err(fail()),
        };
        let output = unit.resources.len().checked_sub(1).ok_or_else(fail)?;
        if plan.seq != 0
            || unit.resources[output].access != MirKernelResourceAccess::Write
            || unit.resources[..output]
                .iter()
                .any(|r| r.access != MirKernelResourceAccess::Read)
            || shapes[output] != expected
        {
            return Err(fail());
        }
        let valid_inputs = match plan.kind {
            BatchedAttentionKind::ProjectionQ
            | BatchedAttentionKind::ProjectionK
            | BatchedAttentionKind::ProjectionV => {
                let width = plan.kv_heads.checked_mul(plan.head_dim).and_then(|width| {
                    if plan.kind == BatchedAttentionKind::ProjectionQ {
                        width.checked_mul(plan.q_per_kv)
                    } else {
                        Some(width)
                    }
                });
                plan.layout.is_some()
                    && output >= 2
                    && shapes[0] == [0, plan.hidden]
                    && width.is_some_and(|width| shapes[1] == [plan.hidden, width])
                    && unit.resources[1..output]
                        .iter()
                        .all(|r| r.version.shape.is_some())
            }
            BatchedAttentionKind::Scores => {
                plan.layout.is_none()
                    && output == 2
                    && shapes[0] == [plan.kv_heads, plan.q_per_kv, 0, plan.head_dim]
                    && shapes[1] == [plan.kv_heads, 0, plan.head_dim]
            }
            BatchedAttentionKind::Softmax => {
                plan.layout.is_none() && output == 1 && shapes[0] == expected
            }
            BatchedAttentionKind::ContextSequenceMajor => return Err(fail()),
        };
        return if valid_inputs {
            Ok(LaunchStages::Empty)
        } else {
            Err(fail())
        };
    }
    if unit.resources.len() < 4 {
        return Err(fail());
    }
    let [q, k, v, ..] = shapes else {
        return Err(fail());
    };
    let outputs: Vec<_> = unit
        .resources
        .iter()
        .zip(shapes)
        .filter(|(resource, _)| resource.access == MirKernelResourceAccess::Write)
        .collect();
    if unit.resources[..3]
        .iter()
        .any(|r| r.access == MirKernelResourceAccess::Write)
        || outputs.len() != 1
        || q.as_slice() != [plan.kv_heads, plan.q_per_kv, 0, plan.head_dim]
        || k.len() != 3
        || k[0] != plan.kv_heads
        || k[1] == 0
        || k[2] != plan.head_dim
        || v != k
        || outputs[0].1.as_slice() != [0, plan.hidden]
    {
        return Err(fail());
    }
    Ok(LaunchStages::Empty)
}

// RoPE's scalar values are checked by the dispatcher before it honors Empty. Its shape law
// identifies the rank-two input and rank-three angle table even when scalar bindings intervene.
fn empty_rope(
    unit: &KernelUnit,
    plan: &crate::kernel_plan::RopePlan,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty rope call".to_owned())],
        )
    };
    unit.plan.validate().map_err(|_| fail())?;
    if !plan.per_row
        || unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || unit
            .resources
            .iter()
            .zip(shapes)
            .zip(&counts)
            .any(|((resource, shape), &count)| {
                resource
                    .version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
                    || (resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                        && resource.version.element_count != count)
            })
    {
        return Err(fail());
    }
    let outputs: Vec<_> = unit
        .resources
        .iter()
        .enumerate()
        .filter(|(_, resource)| resource.access == MirKernelResourceAccess::Write)
        .map(|(index, _)| index)
        .collect();
    let inputs: Vec<_> = unit
        .resources
        .iter()
        .enumerate()
        .filter(|(index, resource)| {
            resource.access == MirKernelResourceAccess::Read && shapes[*index].len() == 2
        })
        .map(|(index, _)| index)
        .collect();
    let tables: Vec<_> = unit
        .resources
        .iter()
        .enumerate()
        .filter(|(index, resource)| {
            resource.access == MirKernelResourceAccess::Read && shapes[*index].len() == 3
        })
        .map(|(index, _)| index)
        .collect();
    let ([output], [input], [table]) = (outputs.as_slice(), inputs.as_slice(), tables.as_slice())
    else {
        return Err(fail());
    };
    let [rows, width] = shapes[*input].as_slice() else {
        return Err(fail());
    };
    let [table_rows, pairs, lanes] = shapes[*table].as_slice() else {
        return Err(fail());
    };
    let dim = pairs.checked_mul(2).ok_or_else(fail)?;
    let runtime_scalars =
        usize::from(plan.pos.literal().is_none()) + usize::from(plan.dim.literal().is_none());
    let scalar_count = unit.resources.len().saturating_sub(3);
    if scalar_count > runtime_scalars
        || (runtime_scalars > 0 && scalar_count == 0)
        || *rows != 0
        || *width == 0
        || dim == 0
        || dim > *width
        || *lanes != 3
        || *table_rows != *rows
        || shapes[*output] != shapes[*input]
        || counts[*output] != 0
        || unit.resources[*input].version.element_ty != unit.resources[*output].version.element_ty
        || unit.resources[*input].version.element_ty != unit.resources[*table].version.element_ty
        || plan.rows.literal().is_some_and(|value| value != *rows)
        || plan.width.literal().is_some_and(|value| value != *width)
        || plan.dim.literal().is_some_and(|value| value != dim)
        || unit.resources.iter().enumerate().any(|(index, resource)| {
            index != *input
                && index != *table
                && index != *output
                && (resource.access != MirKernelResourceAccess::Read || shapes[index] != [1])
        })
    {
        return Err(fail());
    }
    Ok(LaunchStages::Empty)
}

fn empty_normalization(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
    let fail = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "invalid empty normalization call".to_owned())],
        )
    };
    let (dims, axis, gamma_width, dynamic_epsilon, rms) = match &unit.plan {
        CollectionKernelPlan::LayerNormalization(plan) => (
            plan.dims,
            plan.axis,
            None,
            matches!(plan.epsilon, crate::kernel_plan::PlanEpsilon::Dynamic),
            false,
        ),
        CollectionKernelPlan::RmsNormalization(plan) => (
            plan.dims,
            plan.axis,
            (plan.width != 0).then_some(plan.width),
            matches!(plan.epsilon, crate::kernel_plan::PlanEpsilon::Dynamic),
            true,
        ),
        _ => return Err(fail()),
    };
    let output = unit
        .resources
        .iter()
        .position(|r| r.access == MirKernelResourceAccess::Write)
        .ok_or_else(fail)?;
    if unit.resources.len() < 2
        || unit.resources[0].access != MirKernelResourceAccess::Read
        || unit
            .resources
            .iter()
            .filter(|r| r.access != MirKernelResourceAccess::Read)
            .count()
            != 1
        || unit.resources[output].version.element_ty != unit.resources[0].version.element_ty
        || unit
            .resources
            .iter()
            .zip(shapes)
            .zip(&counts)
            .any(|((r, s), &count)| {
                r.version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != s)
                    || (r.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                        && r.version.element_count != count)
            })
        || unit.launch.workgroup.x == 0
        || unit.launch.workgroup.y == 0
        || unit.launch.workgroup.z == 0
        || !(1..=2).contains(&shapes[0].len())
        || shapes[output] != shapes[0]
        || shapes[0]
            .iter()
            .any(|&extent| u32::try_from(extent).is_err())
        || usize::try_from(axis).ok() != shapes[0].len().checked_sub(1)
    {
        return Err(fail());
    }
    let width = *shapes[0].last().ok_or_else(fail)?;
    if gamma_width.is_some_and(|expected| expected != width)
        || matches!(dims, RowOpDims::Literal { width: w, .. } if w != width)
        || dims.shape().is_some_and(|declared| {
            declared.rank() != shapes[0].len()
                || declared
                    .axes()
                    .iter()
                    .zip(&shapes[0])
                    .any(|(dim, &actual)| dim.literal().is_some_and(|expected| expected != actual))
        })
    {
        return Err(fail());
    }
    let mut vectors = 0;
    let mut scalars = 0;
    for (index, (resource, shape)) in unit.resources.iter().zip(shapes).enumerate().skip(1) {
        if index == output {
            continue;
        }
        if resource.access != MirKernelResourceAccess::Read {
            return Err(fail());
        }
        if shape.as_slice() == [width]
            && resource.version.element_ty == unit.resources[0].version.element_ty
        {
            vectors += 1;
        } else if dynamic_epsilon && shape.as_slice() == [1] {
            scalars += 1;
        } else {
            return Err(fail());
        }
    }
    if scalars > 1 || (rms && vectors == 0) {
        return Err(fail());
    }
    if width == 0 {
        return Err(GeometryError::new(
            GEOMETRY_EMPTY_REDUCTION_AXIS,
            Vec::new(),
        ));
    }
    let rows = counts[0] / width;
    if matches!(dims, RowOpDims::Literal { rows: expected, .. } if expected != rows) {
        return Err(fail());
    }
    unit.plan.validate().map_err(|_| fail())?;
    if counts[0] == 0 {
        Ok(LaunchStages::Empty)
    } else {
        geometry_for_call(unit, shapes).map(LaunchStages::Single)
    }
}

/// Derive all launch stages, preserving their required producer-before-consumer order.
///
/// `shapes` follows [`geometry_for_call`]'s resource-order convention. Plans other than `Scan` and
/// `GridReduce` normally delegate to that API and return [`LaunchStages::Single`].
/// Elementwise and lane-grid plans return [`LaunchStages::Empty`] for an empty domain
/// after validating resource counts, ranks, and applicable elementwise shape laws. Runtime
/// rank-two gathers, transposes, permutes, scatter-add, dense and quantized matmul with an empty output or contraction,
/// shared-input GEMV with all outputs empty, row and causal softmax, log-sum-exp, layer/RMS
/// normalization, and RoPE also return empty after validating their shapes. A RoPE caller must
/// additionally check the bound scalar values before honoring `Empty`.
///
/// For ungrouped whole-grid reduction, let `n` be the named source's element count and `w` the
/// plan workgroup. The grids are `min(ceil(n / w), partials_cap)` workgroups, then one.
/// A zero source extent returns [`LaunchStages::Empty`] after common shape/rank checks and
/// source-rank validation, before workgroup/group-count and index-width checks on the nonempty
/// path. A nonzero partial capacity is an admitted-plan precondition, not rechecked here.
///
/// Grouped reduction multiplies both stage grids by the plan's group count, limits partial rows
/// through `kernel_plan::grouped_partial_rows`, and requires every written shape to equal the
/// declared group shape. An empty grouped source or any other empty resource is refused.
///
/// Scan delegates shape/scratch rules to [`scan_layout_for_call`]. Its grids are `blocks * groups`,
/// `ceil(groups / workgroup)`, and `ceil(elements / workgroup)`. An empty scan returns
/// [`LaunchStages::Empty`] after validating its layout.
///
/// # Errors
///
/// Propagates delegated shape/plan errors. Reduction additionally refuses an absent/wrong-rank
/// source, more than `i32::MAX` source elements, zero workgroup/group count, overflowing group
/// counts or stage extents, inconsistent grouped output shapes, and grids that do not fit `u32`.
/// Scan stage grid overflow returns [`GEOMETRY_EXTENT_OVERFLOW`], and a planned first-stage lane
/// count above the 32-bit addressable range returns [`GEOMETRY_SCAN_LANE_COUNT_LIMIT`]. No target
/// limits or actual scratch allocations are checked; the caller supplies a valid admitted plan.
pub fn launch_stages_for_call(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<LaunchStages, GeometryError> {
    // Transpose and permute validate their shape laws through the ordinary geometry
    // path, then skip a zero grid before any buffer binding.
    if matches!(
        &unit.plan,
        CollectionKernelPlan::Transpose(_)
            | CollectionKernelPlan::Permute(_)
            | CollectionKernelPlan::LogSumExp(_)
    ) && shapes.iter().any(|shape| shape.contains(&0))
    {
        let geometry = geometry_for_call(unit, shapes)?;
        if geometry.grid.contains(&0) {
            return Ok(LaunchStages::Empty);
        }
    }
    if let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
        && empty_dense_matmul(unit, plan, shapes)?
    {
        return Ok(LaunchStages::Empty);
    }
    if let CollectionKernelPlan::QuantizedMatMul(plan) = &unit.plan
        && (plan.m == 0
            || plan.k == 0
            || plan.n == 0
            || shapes.iter().any(|shape| shape.contains(&0)))
        && empty_quantized_matmul(unit, plan, shapes)?
    {
        return Ok(LaunchStages::Empty);
    }
    if let CollectionKernelPlan::GroupedMatMul(plan) = &unit.plan
        && (plan.m == 0
            || plan.n == 0
            || plan.k == 0
            || plan.groups == 0
            || shapes.iter().any(|shape| shape.contains(&0)))
    {
        return empty_grouped_matmul(unit, plan, shapes);
    }
    if let CollectionKernelPlan::SsmConv1d(plan) = &unit.plan
        && (plan.length == 0 || plan.channels == 0 || shapes.iter().any(|shape| shape.contains(&0)))
    {
        if plan.length != 0 && plan.channels != 0 {
            return Err(GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "nonempty SSM output".to_owned())],
            ));
        }
        return empty_ssm(
            unit,
            shapes,
            true,
            plan.length,
            plan.channels,
            plan.kernel_width,
        );
    }
    if let CollectionKernelPlan::SsmScan(plan) = &unit.plan
        && (plan.length == 0
            || plan.state_dim == 0
            || shapes.iter().any(|shape| shape.contains(&0)))
    {
        if plan.length != 0 && plan.state_dim != 0 {
            return Err(GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "nonempty SSM output".to_owned())],
            ));
        }
        return empty_ssm(unit, shapes, false, plan.length, plan.state_dim, 0);
    }
    if let CollectionKernelPlan::BatchedAttention(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        return empty_attention(unit, plan, shapes);
    }
    if let CollectionKernelPlan::SharedInputGemv(plan) = &unit.plan
        && plan.products.iter().all(|product| product.rows == 0)
    {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let fail = || {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "invalid empty shared-input GEMV call".to_owned())],
            )
        };
        if !plan.is_valid()
            || unit.launch.workgroup.x == 0
            || unit.launch.workgroup.y == 0
            || unit.launch.workgroup.z == 0
            || unit
                .resources
                .iter()
                .zip(shapes)
                .zip(&counts)
                .any(|((resource, shape), &count)| {
                    resource
                        .version
                        .shape
                        .as_ref()
                        .is_some_and(|declared| declared != shape)
                        || (resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                            && resource.version.element_count != count)
                })
        {
            return Err(fail());
        }
        let check = |binding, access, expected: &[u64]| {
            let mut matches = unit.resources.iter().zip(shapes).filter(|(resource, _)| {
                resource.binding.binding == binding && resource.binding.group == 0
            });
            let Some((resource, shape)) = matches.next() else {
                return Err(fail());
            };
            if matches.next().is_some() || resource.access != access || shape != expected {
                return Err(fail());
            }
            Ok(())
        };
        check(plan.input, MirKernelResourceAccess::Read, &[plan.width])?;
        for product in &plan.products {
            check(
                product.weight,
                MirKernelResourceAccess::Read,
                &[0, plan.width],
            )?;
            check(product.output, MirKernelResourceAccess::Write, &[0])?;
        }
        if unit.resources.iter().any(|resource| {
            resource.binding.group != 0
                || (resource.binding.binding != plan.input
                    && !plan.products.iter().any(|product| {
                        resource.binding.binding == product.weight
                            || resource.binding.binding == product.output
                    }))
        }) {
            return Err(fail());
        }
        return Ok(LaunchStages::Empty);
    }
    if let CollectionKernelPlan::Rope(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        return empty_rope(unit, plan, shapes);
    }
    // Normalization has no identity for an empty row, but an empty outer
    // domain is safe once all input, parameter and output shapes agree.
    if matches!(
        unit.plan,
        CollectionKernelPlan::LayerNormalization(_) | CollectionKernelPlan::RmsNormalization(_)
    ) && shapes.iter().any(|shape| shape.contains(&0))
    {
        return empty_normalization(unit, shapes);
    }
    if let CollectionKernelPlan::RowSoftmax(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let fail = || {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "invalid empty row softmax call".to_owned())],
            )
        };
        let masked = plan.batched.as_ref().and_then(|batch| batch.mask.as_ref());
        if unit.resources.len() != 2 + usize::from(masked.is_some())
            || unit.resources[0].access != MirKernelResourceAccess::Read
            || unit
                .resources
                .last()
                .is_none_or(|r| r.access != MirKernelResourceAccess::Write)
            || unit
                .resources
                .iter()
                .any(|r| r.version.element_ty != unit.resources[0].version.element_ty)
            || unit.resources.iter().zip(shapes).any(|(resource, shape)| {
                resource
                    .version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
            })
            || unit.launch.workgroup.x == 0
            || unit.launch.workgroup.y == 0
            || unit.launch.workgroup.z == 0
            || !(1..=4).contains(&shapes[0].len())
            || shapes.last() != Some(&shapes[0])
            || usize::try_from(plan.axis).ok() != shapes[0].len().checked_sub(1)
        {
            return Err(fail());
        }
        let width = *shapes[0].last().ok_or_else(fail)?;
        if plan.dims.shape().is_some_and(|declared| {
            declared.rank() != shapes[0].len()
                || declared
                    .axes()
                    .iter()
                    .zip(&shapes[0])
                    .any(|(dim, &actual)| dim.literal().is_some_and(|expected| expected != actual))
        }) || matches!(plan.dims, RowOpDims::Literal { width: expected, .. } if expected != width)
        {
            return Err(fail());
        }
        if width == 0 {
            return Err(GeometryError::new(
                GEOMETRY_EMPTY_REDUCTION_AXIS,
                Vec::new(),
            ));
        }
        unit.plan.validate().map_err(|_| fail())?;
        let rows = counts[0] / width;
        match plan.dims {
            RowOpDims::Literal {
                rows: expected_rows,
                width: expected_width,
            } if rows != expected_rows || width != expected_width => return Err(fail()),
            RowOpDims::Runtime { shape, .. }
                if shape.rank() != shapes[0].len()
                    || shape.axes().iter().zip(&shapes[0]).any(|(dim, &actual)| {
                        dim.literal().is_some_and(|expected| expected != actual)
                    }) =>
            {
                return Err(fail());
            }
            _ => {}
        }
        if let Some(batch) = &plan.batched {
            if rows != batch.batch || width != batch.width {
                return Err(fail());
            }
        }
        if let Some(mask) = masked {
            let mask_shape = &shapes[1];
            let cutoff = mask_shape
                .iter()
                .position(|&dim| dim != 1)
                .unwrap_or(mask_shape.len());
            if unit.resources[1].access != MirKernelResourceAccess::Read
                || counts[1] != mask.count
                || mask_shape.is_empty()
                || mask_shape.len() > shapes[0].len()
                || mask_shape
                    .iter()
                    .skip(cutoff)
                    .zip(
                        shapes[0]
                            .iter()
                            .skip(shapes[0].len().saturating_sub(mask_shape.len()) + cutoff),
                    )
                    .any(|(mask, score)| mask != score)
            {
                return Err(fail());
            }
        }
        if counts[0] == 0 {
            return Ok(LaunchStages::Empty);
        }
    }
    if let CollectionKernelPlan::CausalMaskedSoftmax(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let fail = || {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "invalid empty causal softmax call".to_owned())],
            )
        };
        if unit.resources.len() != 2
            || unit.resources[0].access != MirKernelResourceAccess::Read
            || unit.resources[1].access != MirKernelResourceAccess::Write
            || unit.resources[0].version.element_ty != unit.resources[1].version.element_ty
            || unit.resources.iter().zip(shapes).any(|(resource, shape)| {
                resource
                    .version
                    .shape
                    .as_ref()
                    .is_some_and(|declared| declared != shape)
            })
            || unit.launch.workgroup.x == 0
            || unit.launch.workgroup.y == 0
            || unit.launch.workgroup.z == 0
            || !(2..=4).contains(&shapes[0].len())
            || shapes[0] != shapes[1]
            || matches!(plan.dims, RowOpDims::Literal { rows, width } if shapes[0].as_slice() != [rows, width] || rows != plan.rows || width != plan.cols)
            || plan.dims.shape().is_some_and(|declared| {
                declared.rank() != shapes[0].len()
                    || declared
                        .axes()
                        .iter()
                        .zip(&shapes[0])
                        .any(|(dim, &actual)| {
                            dim.literal().is_some_and(|expected| expected != actual)
                        })
            })
        {
            return Err(fail());
        }
        if shapes[0].last() == Some(&0) {
            return Err(GeometryError::new(
                GEOMETRY_EMPTY_REDUCTION_AXIS,
                Vec::new(),
            ));
        }
        unit.plan.validate().map_err(|_| fail())?;
        let geometry = causal_softmax_geometry(unit, plan, shapes, &counts)?;
        if geometry.grid.contains(&0) {
            return Ok(LaunchStages::Empty);
        }
    }
    if let CollectionKernelPlan::ScatterAdd(plan) = &unit.plan
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let fail = || {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![(
                    "reason",
                    "scatter-add resources disagree with plan".to_owned(),
                )],
            )
        };
        unit.plan.validate().map_err(|_| fail())?;
        check_scatter_add_shapes(plan, unit, shapes).map_err(|_| fail())?;
        if unit.launch.workgroup.x == 0
            || unit.launch.workgroup.y == 0
            || unit.launch.workgroup.z == 0
            || unit
                .resources
                .iter()
                .zip(shapes)
                .zip(&counts)
                .any(|((resource, shape), &count)| {
                    resource
                        .version
                        .shape
                        .as_ref()
                        .is_some_and(|declared| declared != shape)
                        || (resource.version.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                            && resource.version.element_count != count)
                })
        {
            return Err(fail());
        }
        if output_count(unit, &counts)? == 0 {
            return Ok(LaunchStages::Empty);
        }
    }
    // Rank-two gather has an output domain [ids, width]. Validate the
    // complete relationship before omitting the launch, including any literal
    // dimensions retained in the plan.
    if let CollectionKernelPlan::Gather(plan) = &unit.plan
        && plan.outer == 1
        && plan.axis == 0
        && shapes.iter().any(|shape| shape.contains(&0))
    {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let mismatch = || {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![(
                    "reason",
                    "gather resources disagree with the call shapes".to_owned(),
                )],
            )
        };
        let [table, ids, output] = shapes else {
            return Err(mismatch());
        };
        let ([rows, width], [count], [out_count, out_width]) =
            (table.as_slice(), ids.as_slice(), output.as_slice())
        else {
            return Err(mismatch());
        };
        if *count != *out_count
            || *width != *out_width
            || plan.table_rows.literal().is_some_and(|n| n != *rows)
            || plan.table_cols.literal().is_some_and(|n| n != *width)
            || plan.id_count.literal().is_some_and(|n| n != *count)
            || unit.resources[0].access != MirKernelResourceAccess::Read
            || unit.resources[1].access != MirKernelResourceAccess::Read
            || unit.resources[2].access != MirKernelResourceAccess::Write
        {
            return Err(mismatch());
        }
        if counts[2] == 0 {
            return Ok(LaunchStages::Empty);
        }
    }
    // An empty elementwise or lane domain has no invocation, but still needs
    // the same resource-count, rank and shape checks as a nonempty call.
    if matches!(
        unit.plan,
        CollectionKernelPlan::Elementwise | CollectionKernelPlan::LaneGrid { .. }
    ) {
        let counts = element_counts_allowing_empty(unit, shapes, None, true)?;
        let empty = match &unit.plan {
            CollectionKernelPlan::Elementwise => {
                validate_elementwise_call_shapes(unit, shapes)?;
                output_count(unit, &counts)? == 0
            }
            CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                nested_workgroup,
                group_outer_axes,
                head_axes,
            } => {
                if let Some(source_resource) = *source_resource {
                    let shape = shapes.get(source_resource).ok_or_else(|| {
                        GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![("reason", "lane source resource out of range".to_owned())],
                        )
                    })?;
                    if shape.len() != usize::from(*rank) {
                        return Err(rank_mismatch(
                            source_resource,
                            usize::from(*rank),
                            shape.len(),
                        ));
                    }
                    if nested_workgroup == &Some(0) {
                        return Err(GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![("reason", "zero workgroup".to_owned())],
                        ));
                    }
                    if nested_workgroup.is_some() || group_outer_axes.is_some() {
                        let axes = group_outer_axes.map_or(usize::from(*rank), usize::from);
                        let prefix = shape
                            .get(..axes)
                            .ok_or_else(|| rank_mismatch(source_resource, axes, shape.len()))?;
                        prefix.contains(&0)
                    } else if head_axes.is_empty() {
                        counts[source_resource] == 0
                    } else {
                        lane_head_elements(head_axes, shapes)? == 0
                    }
                } else {
                    if head_axes.is_empty()
                        || head_axes.len() != usize::from(*rank)
                        || nested_workgroup.is_some()
                        || group_outer_axes.is_some()
                    {
                        return Err(GeometryError::new(
                            GEOMETRY_SHAPE_NOT_COVERED,
                            vec![(
                                "reason",
                                "source-free lane requires a nonempty head domain".to_owned(),
                            )],
                        ));
                    }
                    lane_head_elements(head_axes, shapes)? == 0
                }
            }
            _ => false,
        };
        if empty {
            return Ok(LaunchStages::Empty);
        }
    }
    if let CollectionKernelPlan::Topk(plan) = &unit.plan {
        return topk_launch_stages(unit, plan, shapes);
    }
    if matches!(unit.plan, CollectionKernelPlan::Scan { .. }) {
        let layout = scan_layout_for_call(unit, shapes)?;
        if layout.elements == 0 {
            return Ok(LaunchStages::Empty);
        }
        let block = [layout.workgroup, 1, 1];
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| {
                GeometryError::new(
                    GEOMETRY_EXTENT_OVERFLOW,
                    vec![("reason", "scan grid exceeds u32".to_owned())],
                )
            })
        };
        return Ok(LaunchStages::Scan([
            CallGeometry {
                grid: [
                    narrow(layout.blocks.checked_mul(layout.groups).ok_or_else(|| {
                        GeometryError::new(GEOMETRY_EXTENT_OVERFLOW, Vec::new())
                    })?)?,
                    1,
                    1,
                ],
                block,
            },
            CallGeometry {
                grid: [
                    narrow(layout.groups.div_ceil(u64::from(layout.workgroup)))?,
                    1,
                    1,
                ],
                block,
            },
            CallGeometry {
                grid: [
                    narrow(layout.elements.div_ceil(u64::from(layout.workgroup)))?,
                    1,
                    1,
                ],
                block,
            },
        ]));
    }
    let CollectionKernelPlan::GridReduce {
        source_resource,
        virtual_extents,
        rank,
        group_shape,
        workgroup,
        partials_cap,
        ..
    } = &unit.plan
    else {
        return geometry_for_call(unit, shapes).map(LaunchStages::Single);
    };
    let counts = element_counts_allowing_empty(
        unit,
        shapes,
        if group_shape.is_none() {
            *source_resource
        } else {
            None
        },
        false,
    )?;
    let uncovered = |reason: &str| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", reason.to_owned())],
        )
    };
    let n = match (source_resource, virtual_extents) {
        (Some(source), None) => {
            let shape = shapes
                .get(*source)
                .ok_or_else(|| uncovered("reduce source resource out of range"))?;
            if shape.len() != usize::from(*rank) {
                return Err(rank_mismatch(*source, usize::from(*rank), shape.len()));
            }
            counts[*source]
        }
        (None, Some(extents)) if extents.len() == usize::from(*rank) => extents
            .iter()
            .try_fold(1u64, |n, extent| n.checked_mul(*extent))
            .ok_or_else(|| uncovered("virtual reduction extent overflow"))?,
        _ => return Err(uncovered("invalid reduction source")),
    };
    if n == 0 {
        return Ok(LaunchStages::Empty);
    }
    if n > i32::MAX as u64 {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![
                ("reason", "elements exceed 32-bit index".to_owned()),
                ("elements", n.to_string()),
            ],
        ));
    }
    let lanes = u64::from(*workgroup);
    if lanes == 0 {
        return Err(uncovered("zero workgroup"));
    }
    let groups = unit
        .plan
        .group_count()
        .ok_or_else(|| uncovered("group count overflows"))?;
    if groups == 0 {
        return Err(uncovered("zero group count"));
    }
    let grouped = matches!(
        &unit.plan,
        CollectionKernelPlan::GridReduce {
            group_shape: Some(_),
            ..
        }
    );
    let rows = if grouped {
        crate::kernel_plan::grouped_partial_rows(*partials_cap, *workgroup, groups)
    } else {
        *partials_cap
    };
    let partials = n.div_ceil(lanes).min(u64::from(rows));
    if let CollectionKernelPlan::GridReduce {
        group_shape: Some(group_shape),
        ..
    } = &unit.plan
    {
        for (resource, shape) in unit.resources.iter().zip(shapes) {
            if resource.access != MirKernelResourceAccess::Read && shape != group_shape {
                return Err(uncovered(
                    "grouped reduction output shape differs from group domain",
                ));
            }
        }
    }
    let first_lanes = partials
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(lanes))
        .filter(|lanes| u32::try_from(*lanes).is_ok())
        .ok_or_else(|| uncovered("grouped reduction launch overflows"))?;
    let combine_lanes = groups
        .checked_mul(lanes)
        .ok_or_else(|| uncovered("grouped combine launch overflows"))?;
    let block = MirWorkgroupSize {
        x: *workgroup,
        y: 1,
        z: 1,
    };
    let stage1 = finish(
        MirKernelDispatchSize {
            x: first_lanes,
            y: 1,
            z: 1,
        },
        block,
    )?;
    let stage2 = finish(
        MirKernelDispatchSize {
            x: combine_lanes,
            y: 1,
            z: 1,
        },
        block,
    )?;
    Ok(LaunchStages::Staged([stage1, stage2]))
}

/// Multiply element extents with checked arithmetic, identifying the resource on error.
/// A rank-zero shape has count one; a zero axis is refused even if a later axis is nonzero.
fn element_count(resource: usize, shape: &[u64]) -> Result<u64, GeometryError> {
    let mut product: u64 = 1;
    for &extent in shape {
        if extent == 0 {
            return Err(GeometryError::new(
                GEOMETRY_ZERO_EXTENT,
                vec![("resource", resource.to_string())],
            ));
        }
        product = product.checked_mul(extent).ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("resource", resource.to_string())],
            )
        })?;
    }
    Ok(product)
}

/// The shared rank-mismatch error: `resource`'s shape has `actual` axes where
/// `expected` were declared.
fn rank_mismatch(resource: usize, expected: usize, actual: usize) -> GeometryError {
    GeometryError::new(
        GEOMETRY_RANK_MISMATCH,
        vec![
            ("resource", resource.to_string()),
            ("expected", expected.to_string()),
            ("actual", actual.to_string()),
        ],
    )
}

/// Choose the first write/read-write slot as the output domain, or refuse if no such slot exists.
/// `counts` must come from the matching resource-order shape pass; no multi-output union is formed.
fn output_count(unit: &KernelUnit, counts: &[u64]) -> Result<u64, GeometryError> {
    unit.resources
        .iter()
        .position(|resource| resource.access != MirKernelResourceAccess::Read)
        .map(|index| counts[index])
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "no written resource".to_owned())],
            )
        })
}

/// Choose the first strictly read-only slot, excluding read-write buffers from this input domain.
/// Requires aligned resource/count vectors and returns a shape refusal if no input qualifies.
fn first_input(unit: &KernelUnit, counts: &[u64]) -> Result<u64, GeometryError> {
    unit.resources
        .iter()
        .position(|resource| resource.access == MirKernelResourceAccess::Read)
        .map(|index| counts[index])
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_SHAPE_NOT_COVERED,
                vec![("reason", "no read resource".to_owned())],
            )
        })
}

/// Derive a one-dimensional thread-per-element launch within the signed 32-bit index domain.
///
/// `elements` above `i32::MAX` is refused. Counts above `GENERIC_1D_MAX_ELEMENTS` but within that
/// limit remain valid with the conservative one-thread workgroup selected by the shared policy.
/// Generic block sizing starts from a synthetic `1 x 1 x 1` signature rather than preserving
/// `unit.launch.workgroup`. Only generic-policy plans widen that signature; a plan such as gather
/// keeps one thread even when the unit's stored static workgroup is wider. The caller has already
/// established a nonempty resource list for the synthetic signature.
fn generic_1d(unit: &KernelUnit, elements: u64) -> Result<CallGeometry, GeometryError> {
    if elements > i32::MAX as u64 {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![
                ("reason", "elements exceed 32-bit index".to_owned()),
                ("elements", elements.to_string()),
                ("max", GENERIC_1D_MAX_ELEMENTS.to_string()),
            ],
        ));
    }
    let dispatch = MirKernelDispatchSize {
        x: elements,
        y: 1,
        z: 1,
    };
    let signature = default_signature(unit, dispatch);
    // Gather retains the conservative block; elementwise and unbatched row softmax use the
    // shared widening policy. LaneGrid also takes that policy, but is not classified as a generic
    // static recipe, so pass None to request generic sizing without changing that classification.
    let plan = match &unit.plan {
        CollectionKernelPlan::LaneGrid { .. } => None,
        plan => Some(plan),
    };
    let workgroup = generic_1d_workgroup(&signature, plan);
    finish(dispatch, workgroup)
}

/// Resolve an explicit head product from the same shapes used to bind the kernel.
///
/// # Errors
/// An axis is absent or its checked extent product overflows.
pub fn lane_head_elements(
    axes: &[LaneGridAxis],
    shapes: &[Vec<u64>],
) -> Result<u64, GeometryError> {
    let bad_axis = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "lockstep lane head extent is missing or overflows".to_owned(),
            )],
        )
    };
    let extents = axes
        .iter()
        .map(|axis| match *axis {
            LaneGridAxis::Literal(count) => Some(u64::from(count)),
            LaneGridAxis::Tensor {
                resource,
                axis,
                inclusive,
            } => shapes
                .get(resource)?
                .get(usize::from(axis))?
                .checked_add(u64::from(inclusive)),
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(bad_axis)?;
    if extents.contains(&0) {
        return Ok(0);
    }
    let count = extents.into_iter().try_fold(1_u64, |count, extent| {
        count.checked_mul(extent).ok_or_else(bad_axis)
    })?;
    if count > u64::from(u32::MAX) {
        return Err(GeometryError::new(
            GEOMETRY_EXTENT_OVERFLOW,
            vec![(
                "reason",
                "lane head exceeds the u32 invocation domain".to_owned(),
            )],
        ));
    }
    Ok(count)
}

/// Clone a matmul plan and resolve its runtime body class from the first two operand shapes.
///
/// The left shape must be rank 2 through 4, interpreted as leading batch axes then `(M, K)`.
/// The right is rank 2 through left-rank with `(K, N)` trailing axes, or rank 1 `(K)` with a rank-2
/// left (then `N = 1`). Right batch axes must be an exact prefix of the left batch axes. Extra
/// shapes, including an output shape, are ignored by this helper.
///
/// Literal plans are returned unchanged after operand-shape checks; their stored `(M, K, N)`
/// and batch facts are not compared with the call here. Runtime plans with flattened result batch
/// count greater than one select `Tiled`; otherwise [`matmul_class_for_extents`] selects the class.
/// Only `dims` changes: tile sizes, workgroups, and stored batch facts remain as supplied. Callers
/// must provide an admitted plan whose retained fields suit the chosen body. Geometry calculation
/// separately compares literal batch products in the `tiled_matmul` helper.
///
/// # Errors
///
/// Returns [`GEOMETRY_SHAPE_NOT_COVERED`] for missing operands, unsupported ranks, mismatched inner
/// dimensions, zero extents, overflowing batch products, incompatible batch prefixes/divisibility,
/// or a runtime plan with `K == 1` (the outer-update body is literal-only). This does not validate
/// resource-list length, output shape, grid limits, or literal plan/call dimension equality.
/// Selecting a class is not proof of that class's availability on a chosen target.
pub fn matmul_launch_plan(
    matmul: &crate::kernel_plan::MatMulPlan,
    shapes: &[Vec<u64>],
) -> Result<crate::kernel_plan::MatMulPlan, GeometryError> {
    if let Some(view) = &matmul.right_view
        && shapes.get(1) != Some(&view.backing_dims)
    {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "strided matmul backing shape differs from the plan".to_owned(),
            )],
        ));
    }
    let extents = matmul_extents(&matmul_operand_shapes(matmul, shapes))?;
    let k1_refusal = || {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "matmul with run-time extents does not cover the K == 1 outer update (literal-only)"
                    .to_owned(),
            )],
        )
    };
    let mut plan = matmul.clone();
    if let MatMulDims::Runtime { .. } = plan.dims {
        // A batched run-time call always launches the batched Tiled body: the
        // OneRow, Gemv and Simdgroup bodies are rank-2-only. The K == 1 outer
        // update stays literal-only for both forms.
        if extents.batch > 1 {
            if extents.k == 1 {
                return Err(k1_refusal());
            }
            plan.dims = MatMulDims::Runtime {
                class: crate::kernel_plan::MatMulClass::Tiled,
            };
            return Ok(plan);
        }
        let Some(class) = matmul_class_for_extents(extents.m, extents.k, extents.n) else {
            return Err(k1_refusal());
        };
        plan.dims = MatMulDims::Runtime { class };
    }
    Ok(plan)
}

/// The call-site shapes a matmul's operand law reads: the bound resource shapes, except that a
/// resident transposed right operand (`MatMulPlan::right_transposed`) is bound as its physical
/// `[N, K]` source and reads here as the logical `[K, N]` view. A static strided
/// operand similarly uses the logical axes carried by its validated view.
#[must_use]
pub fn matmul_operand_shapes<'a>(
    matmul: &crate::kernel_plan::MatMulPlan,
    shapes: &'a [Vec<u64>],
) -> std::borrow::Cow<'a, [Vec<u64>]> {
    if let Some(view) = &matmul.right_view
        && shapes.get(1) == Some(&view.backing_dims)
    {
        let mut logical = shapes.to_vec();
        logical[1] = view.view.dims().to_vec();
        return std::borrow::Cow::Owned(logical);
    }
    match shapes.get(1) {
        Some(right) if matmul.right_transposed && right.len() == 2 => {
            let mut logical = shapes.to_vec();
            logical[1] = vec![right[1], right[0]];
            std::borrow::Cow::Owned(logical)
        }
        _ => std::borrow::Cow::Borrowed(shapes),
    }
}

/// Body classes enumerated when preparing runtime-extent matmul entry points, `Tiled` first.
///
/// This is a dispatch/materialization list, not evidence that every class is supported on every
/// target or that the current call selects it. Use [`matmul_launch_plan`] for call-specific choice.
pub const MATMUL_CLASSES: [crate::kernel_plan::MatMulClass; 4] = {
    use crate::kernel_plan::MatMulClass;
    [
        MatMulClass::Tiled,
        MatMulClass::OneRow,
        MatMulClass::Gemv,
        MatMulClass::Simdgroup,
    ]
};

/// Form a runtime matmul class entry name under the shared suffix convention.
///
/// `Tiled` keeps `entry`; the other classes append `__one_row`, `__gemv`, or `__simdgroup`.
/// Emitters must materialize these names and dispatchers select the class with
/// [`matmul_launch_plan`]. No identifier validation, symbol lookup, or collision check is done;
/// even an empty base is accepted as text.
#[must_use]
pub fn matmul_class_entry(entry: &str, class: crate::kernel_plan::MatMulClass) -> String {
    use crate::kernel_plan::MatMulClass;
    match class {
        MatMulClass::Tiled => entry.to_owned(),
        MatMulClass::OneRow => format!("{entry}__one_row"),
        MatMulClass::Gemv => format!("{entry}__gemv"),
        MatMulClass::Simdgroup => format!("{entry}__simdgroup"),
    }
}

/// The contraction `(m, k, n)` and flattened batch counts folded into the tile grid's y axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MatMulExtents {
    /// Left rows per batch.
    m: u64,
    /// Agreed contraction width.
    k: u64,
    /// Right columns; one for a rank-one right operand.
    n: u64,
    /// Product of the result's leading batch axes — the longer operand
    /// prefix, the same `result_batch = max(left, right)` a literal
    /// `kernel_plan` carries; `1` for a rank-2 contraction.
    batch: u64,
    /// Product of the right operand's leading axes, row-major. One operand's
    /// batch axes are an exact prefix of the other's; `1` for a rank-2 right
    /// operand.
    right_batch: u64,
}

/// The extents and batch facts of the two operand call-site shapes: the left
/// operand is rank 2..=4 (`l_batch, m, k`), the right one rank 1 (only with a
/// rank-2 left) or rank 2..=4 (`r_batch, k, n`).
///
/// Batch sharing is a symmetric prefix relation, not arbitrary broadcasting:
/// either operand's batch axes may be the longer prefix, and the result
/// carries the longer one's product. Validate ranks before slicing trailing
/// axes, require equal inner dimensions and positive extents, and check
/// leading-axis products before computing tile grids. Shapes after the first
/// two are not consulted.
fn matmul_extents(shapes: &[Vec<u64>]) -> Result<MatMulExtents, GeometryError> {
    let uncovered = |reason: &str| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", reason.to_owned())],
        )
    };
    let product = |axes: &[u64]| {
        axes.iter()
            .try_fold(1_u64, |acc, &extent| acc.checked_mul(extent))
    };
    let (Some(left), Some(right)) = (shapes.first(), shapes.get(1)) else {
        return Err(uncovered("matmul needs two operands"));
    };
    if !(2..=4).contains(&left.len()) {
        return Err(uncovered("matmul left operand is not rank 2 to 4"));
    }
    let (l_batch, rows) = left.split_at(left.len() - 2);
    let (m, k) = (rows[0], rows[1]);
    let (r_batch, k_right, n): (&[u64], u64, u64) = match right.as_slice() {
        [k_right] if left.len() == 2 => (&[], *k_right, 1),
        _ if (2..=4).contains(&right.len()) => {
            let (r_batch, tail) = right.split_at(right.len() - 2);
            (r_batch, tail[0], tail[1])
        }
        _ => {
            return Err(uncovered("matmul right operand is not rank 1 or 2 to 4"));
        }
    };
    if k != k_right {
        return Err(uncovered("matmul inner dimensions differ"));
    }
    let batch = product(l_batch).ok_or_else(|| uncovered("matmul batch overflows 64 bits"))?;
    let right_batch =
        product(r_batch).ok_or_else(|| uncovered("matmul batch overflows 64 bits"))?;
    if batch == 0 || right_batch == 0 || m == 0 || k == 0 || n == 0 {
        return Err(uncovered("matmul extents are zero"));
    }
    // The shorter prefix must extend the longer one axis for axis; the
    // result batch then covers every output matrix, whichever side is longer.
    if !(l_batch.starts_with(r_batch) || r_batch.starts_with(l_batch)) {
        return Err(uncovered("matmul batch axes are not a prefix"));
    }
    if !(batch.is_multiple_of(right_batch) || right_batch.is_multiple_of(batch)) {
        return Err(uncovered("matmul batch counts are not multiples"));
    }
    Ok(MatMulExtents {
        m,
        k,
        n,
        batch: batch.max(right_batch),
        right_batch,
    })
}

/// Tile grid `(ceil(N/tile), batch * ceil(M/tile))`, without dividing by the workgroup again.
///
/// `batch` is the result batch: the longer operand prefix's product, matching the `batch` a
/// literal plan carries. Literal plans additionally require matching result/right batch products,
/// but not matching stored contraction dimensions. The caller supplies a valid plan; a zero tile
/// defensively becomes one, while workgroup dimensions are copied without validation. Checked
/// row-block multiplication and `u32` narrowing refuse unrepresentable grids.
fn tiled_matmul(
    matmul: &crate::kernel_plan::MatMulPlan,
    shapes: &[Vec<u64>],
) -> Result<CallGeometry, GeometryError> {
    let plan = matmul_launch_plan(matmul, shapes)?;
    let extents = matmul_extents(&matmul_operand_shapes(matmul, shapes))?;
    // A literal plan carries its batch facts; the call-site shapes must agree
    // with them (a run-time plan has no batch of its own to compare against).
    if matches!(plan.dims, MatMulDims::Literal { .. })
        && (extents.batch != matmul.batch || extents.right_batch != matmul.right_batch)
    {
        return Err(GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![(
                "reason",
                "matmul batch disagrees with the literal plan".to_owned(),
            )],
        ));
    }
    let tile = u64::from(plan.tile.max(1));
    let workgroup = MirWorkgroupSize {
        x: plan.workgroup_x,
        y: plan.workgroup_y,
        z: 1,
    };
    let narrow = |count: u64| {
        u32::try_from(count).map_err(|_| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("extent", count.to_string())],
            )
        })
    };
    let row_blocks = extents
        .batch
        .checked_mul(extents.m.div_ceil(tile))
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("extent", extents.batch.to_string())],
            )
        })?;
    Ok(CallGeometry {
        grid: [narrow(extents.n.div_ceil(tile))?, narrow(row_blocks)?, 1],
        block: [workgroup.x, workgroup.y, workgroup.z],
    })
}

/// Bind a cooperative launch to the product of the leading outer axes. The remaining axes
/// describe an inner domain and must not multiply the number of workgroups.
fn cooperative_outer_geometry(
    resource: usize,
    shape: &[u64],
    outer_axes: usize,
    workgroup: u32,
    overflow_reason: &'static str,
) -> Result<CallGeometry, GeometryError> {
    let outer = shape
        .get(..outer_axes)
        .ok_or_else(|| rank_mismatch(resource, outer_axes, shape.len()))?;
    let count = outer.iter().try_fold(1_u64, |count, &extent| {
        count.checked_mul(extent).ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("resource", resource.to_string())],
            )
        })
    })?;
    cooperative_grid_geometry(count, workgroup, overflow_reason)
}

// An empty resource is safe here only when the evaluated lane grid executes no body.
fn refuse_nonempty_lane_with_empty_resource(
    geometry: CallGeometry,
    shapes: &[Vec<u64>],
) -> Result<CallGeometry, GeometryError> {
    if !geometry.grid.contains(&0)
        && let Some(index) = shapes.iter().position(|shape| shape.contains(&0))
    {
        return Err(GeometryError::new(
            GEOMETRY_ZERO_EXTENT,
            vec![("resource", index.to_string())],
        ));
    }
    Ok(geometry)
}

/// One workgroup per outer coordinate, shared by cooperative lane-grid launches.
fn cooperative_grid_geometry(
    outer_count: u64,
    workgroup: u32,
    overflow_reason: &'static str,
) -> Result<CallGeometry, GeometryError> {
    let dispatch = outer_count
        .checked_mul(u64::from(workgroup))
        .ok_or_else(|| {
            GeometryError::new(
                GEOMETRY_EXTENT_OVERFLOW,
                vec![("reason", overflow_reason.to_owned())],
            )
        })?;
    finish(
        MirKernelDispatchSize {
            x: dispatch,
            y: 1,
            z: 1,
        },
        MirWorkgroupSize {
            x: workgroup,
            y: 1,
            z: 1,
        },
    )
}

/// Convert thread dispatch extents to grid counts using ABI ceiling division, then narrow to `u32`.
/// Zero workgroup axes fail as an uncovered shape; zero dispatch axes remain zero grid axes.
/// No target-specific block, grid, or total-thread limits are applied.
fn finish(
    dispatch: MirKernelDispatchSize,
    workgroup: MirWorkgroupSize,
) -> Result<CallGeometry, GeometryError> {
    let count = workgroup_count_for_dispatch(dispatch, workgroup).map_err(|_| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", "zero workgroup".to_owned())],
        )
    })?;
    let narrow = |value: u64| {
        u32::try_from(value).map_err(|_| {
            GeometryError::new(GEOMETRY_EXTENT_OVERFLOW, vec![("grid", value.to_string())])
        })
    };
    Ok(CallGeometry {
        grid: [narrow(count.x)?, narrow(count.y)?, narrow(count.z)?],
        block: [workgroup.x, workgroup.y, workgroup.z],
    })
}

/// Build a synthetic signature for [`generic_1d_workgroup`], not a replacement kernel ABI.
///
/// Only workgroup/dispatch and plan determine sizing; placeholder resources keep the real
/// function/element type while avoiding reconstruction of the entire static signature. Requires
/// at least one resource, as established by generic domain selection before calling this helper.
fn default_signature(
    unit: &KernelUnit,
    dispatch_size: MirKernelDispatchSize,
) -> MirKernelSignature {
    let resource = |binding: u32, role: MirKernelResourceRole, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: unit.resources[0].version.element_ty,
        element_count: dispatch_size.x,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: unit.function,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size,
    }
}

/// Diagnostic labels for refusals, keeping unsupported batched row softmax distinct from its
/// supported unbatched form. Labels are context, not the error's stable code.
fn plan_name(plan: &CollectionKernelPlan) -> &'static str {
    match plan {
        CollectionKernelPlan::Elementwise => "Elementwise",
        CollectionKernelPlan::TiledMatMul(_) => "TiledMatMul",
        CollectionKernelPlan::SharedInputGemv(_) => "SharedInputGemv",
        CollectionKernelPlan::TreeReduction(_) => "TreeReduction",
        CollectionKernelPlan::Transpose(_) => "Transpose",
        CollectionKernelPlan::Permute(_) => "Permute",
        CollectionKernelPlan::AxisReduction(_) => "AxisReduction",
        CollectionKernelPlan::RowSoftmax(_) => "RowSoftmax(batched)",
        CollectionKernelPlan::LayerNormalization(_) => "LayerNormalization",
        CollectionKernelPlan::Gather(_) => "Gather",
        CollectionKernelPlan::ScatterAdd(_) => "ScatterAdd",
        CollectionKernelPlan::Indexed(_) => "Indexed",
        CollectionKernelPlan::RmsNormalization(_) => "RmsNormalization",
        CollectionKernelPlan::Rope(_) => "Rope",
        CollectionKernelPlan::CausalMaskedSoftmax(_) => "CausalMaskedSoftmax",
        CollectionKernelPlan::CruxEntropia(_) => "CruxEntropia",
        CollectionKernelPlan::IntegerCrossEntropy(_) => "integer-cross-entropy",
        CollectionKernelPlan::LogSumExp(_) => "logsumexp",
        CollectionKernelPlan::Topk(_) => "tensor-topk",
        CollectionKernelPlan::QuantizedMatMul(_) => "QuantizedMatMul",
        CollectionKernelPlan::GroupedMatMul(_) => "GroupedMatMul",
        CollectionKernelPlan::BatchedAttention(_) => "BatchedAttention",
        CollectionKernelPlan::SsmConv1d(_) => "SsmConv1d",
        CollectionKernelPlan::SsmScan(_) => "SsmScan",
        CollectionKernelPlan::DistributedSum(_) => "DistributedSum",
        CollectionKernelPlan::LaneGrid { .. } => "LaneGrid",
        CollectionKernelPlan::SingleLane => "SingleLane",
        CollectionKernelPlan::GridReduce { .. } => "GridReduce",
        CollectionKernelPlan::Scan { .. } => "Scan",
    }
}

#[cfg(test)]
#[path = "launch_geometry_test.rs"]
mod tests;

/// Per-call scan partition and byte capacities shared by geometry and scratch binding.
///
/// Produced by [`scan_layout_for_call`]; this record allocates no storage and is publicly
/// constructible without checks. Prefix storage covers padded source chunks; summary storage
/// reserves the full plan capacity even when fewer block rows are active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanLayout {
    /// Flattened source element count; may be zero for a source with a zero axis.
    pub elements: u64,
    /// Active block rows per group, bounded by the plan's grouped partial-row policy.
    /// Stage one launches `blocks * groups` workgroups; zero for an empty source.
    pub blocks: u64,
    /// Source elements per block row, `ceil(elements / blocks)`, or zero when `blocks` is zero.
    pub chunk_elements: u64,
    /// Nonzero plan-declared group count, not inferred from the runtime source shape.
    pub groups: u64,
    /// Nonzero threads per workgroup shared by all three scan stages.
    pub workgroup: u32,
    /// Prefix scratch bytes: `blocks * chunk_elements * plan.element_bytes`, including padding.
    /// No extra group-count factor is applied; zero when there are no active blocks.
    pub prefix_bytes: u64,
    /// Summary scratch bytes: `plan.blocks_cap * groups * partial_layout.element_bytes()`.
    /// This reserves full capacity, not just the active `blocks` rows.
    pub partials_bytes: u64,
}

/// Resolve a scan's source-shaped output, partition counts, and scratch byte requirements.
///
/// `shapes` has one axis vector per resource, including outputs. The plan's named source must have
/// the plan rank, and every non-read resource must have exactly that source shape. This path does
/// not run the common declared-resource rank checks, inspect other read-resource shapes, or compare
/// static element counts. The caller supplies the remaining call and plan invariants.
///
/// Source products may be zero but must fit signed 32-bit indexing; a rank-zero source has product
/// one if admitted by the supplied plan. Product evaluation is checked in axis order; a zero axis
/// does not suppress an overflow on an earlier prefix. Empty admitted sources yield zero
/// blocks/chunk/prefix bytes but still reserve full summary capacity. Active rows shrink with
/// group count through `kernel_plan::grouped_partial_rows`. Prefix bytes have no extra group-count
/// factor, whereas summaries reserve `blocks_cap` rows for every group; consumers must use these
/// distinct sizes rather than allocating both buffers from the active stage-one grid.
///
/// # Errors
///
/// Returns [`GEOMETRY_SHAPE_NOT_COVERED`] with a `reason` for a non-scan plan, wrong resource-list
/// length, absent/wrong-rank source, overflowing source count, too many source elements, an output
/// shape unlike the source, zero workgroup/capacity/group count/element width, or scratch-byte
/// overflow. A first-stage lane count above the 32-bit addressable range returns
/// [`GEOMETRY_SCAN_LANE_COUNT_LIMIT`] with `elements`, `buckets`, `lanes`, and `limit`. It does not
/// check target allocation limits or narrow stage grids; the latter belongs to
/// [`launch_stages_for_call`].
pub fn scan_layout_for_call(
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
) -> Result<ScanLayout, GeometryError> {
    let fail = |reason: &str| {
        GeometryError::new(
            GEOMETRY_SHAPE_NOT_COVERED,
            vec![("reason", reason.to_owned())],
        )
    };
    let CollectionKernelPlan::Scan {
        source_resource,
        rank,
        workgroup,
        blocks_cap,
        group_count,
        partial_layout,
        element_bytes,
        ..
    } = &unit.plan
    else {
        return Err(fail("scan layout requested for another plan"));
    };
    if shapes.len() != unit.resources.len() {
        return Err(fail("scan resource shape count"));
    }
    let source = shapes
        .get(*source_resource)
        .ok_or_else(|| fail("scan source resource"))?;
    if source.len() != usize::from(*rank) {
        return Err(fail("scan source rank"));
    }
    let elements = source
        .iter()
        .try_fold(1u64, |n, extent| n.checked_mul(*extent))
        .ok_or_else(|| fail("scan source element count overflows"))?;
    if elements > i32::MAX as u64 {
        return Err(fail("scan source exceeds portable index width"));
    }
    for (resource, shape) in unit.resources.iter().zip(shapes) {
        if resource.access != MirKernelResourceAccess::Read && shape != source {
            return Err(fail("scan output shape differs from source"));
        }
    }
    if *workgroup == 0 || *blocks_cap == 0 || *group_count == 0 || *element_bytes == 0 {
        return Err(fail("scan layout has a zero width or capacity"));
    }
    // All stage emitters must use the same row limit: the prefix pass launches `blocks * groups`
    // workgroups, so reducing rows keeps its lane indices within the shared 32-bit grid domain.
    let groups = u64::from(*group_count);
    let blocks = elements.div_ceil(u64::from(*workgroup)).min(u64::from(
        crate::kernel_plan::grouped_partial_rows(*blocks_cap, *workgroup, u64::from(*group_count)),
    ));
    // Every stage emitter uses the same row limit. A single grouped row can still exceed the
    // addressable lane range when the group count itself is large; refuse that planned launch
    // here, before scratch allocation or launch submission.
    let first_stage_lanes = u128::from(blocks) * u128::from(groups) * u128::from(*workgroup);
    let lane_limit = u128::from(u32::MAX);
    if first_stage_lanes > lane_limit {
        return Err(GeometryError::new(
            GEOMETRY_SCAN_LANE_COUNT_LIMIT,
            vec![
                ("elements", elements.to_string()),
                ("buckets", groups.to_string()),
                ("lanes", first_stage_lanes.to_string()),
                ("limit", lane_limit.to_string()),
            ],
        ));
    }
    let chunk_elements = if blocks == 0 {
        0
    } else {
        elements.div_ceil(blocks)
    };
    let prefix_bytes = blocks
        .checked_mul(chunk_elements)
        .and_then(|n| n.checked_mul(u64::from(*element_bytes)))
        .ok_or_else(|| fail("scan prefix scratch overflows"))?;
    let partials_bytes = u64::from(*blocks_cap)
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(u64::from(partial_layout.element_bytes())))
        .ok_or_else(|| fail("scan summary scratch overflows"))?;
    Ok(ScanLayout {
        elements,
        blocks,
        chunk_elements,
        groups,
        workgroup: *workgroup,
        prefix_bytes,
        partials_bytes,
    })
}

/// Form the scan summary-carry entry by appending `_carries` to the local-prefix entry.
///
/// Returns text without checking symbol existence, identifier validity, or collisions. The
/// dispatcher uses this for the second geometry in [`LaunchStages::Scan`].
#[must_use]
pub fn scan_carries_entry(entry: &str) -> String {
    format!("{entry}_carries")
}

/// Form the final scan output-application entry by appending `_apply` to the base entry.
///
/// Returns text without validation; the emitter must materialize this symbol for the third
/// geometry in [`LaunchStages::Scan`]. An empty base is not rejected.
#[must_use]
pub fn scan_apply_entry(entry: &str) -> String {
    format!("{entry}_apply")
}

/// Entry symbols a unit registers and launches, in dispatch order.
///
/// The unit entry comes first. A runtime-dimension [`CollectionKernelPlan::TiledMatMul`] expands
/// to its [`MATMUL_CLASSES`] names instead, whose `Tiled` class is the base entry itself. A
/// whole-grid reduction then appends its [`grid_reduce_combine_entry`] stage, and a scan appends
/// its [`scan_carries_entry`] and [`scan_apply_entry`] stages.
///
/// This is the naming rule only: it checks no symbol, materializes no entry, and allocates no
/// scratch. Registration and row attribution must both use this list so the symbols a unit
/// launches and the names it is credited with cannot drift apart. A KIR-owned unit is the
/// exception, and it is why callers that register must filter on ownership first: KIR prints its
/// own program stages and launches them under the unit entry, so it never launches the companion
/// names returned here.
#[must_use]
pub fn launched_entries(unit: &KernelUnit) -> Vec<String> {
    let combine = matches!(unit.plan, CollectionKernelPlan::GridReduce { .. })
        .then(|| grid_reduce_combine_entry(&unit.entry));
    let classes: Vec<String> = match &unit.plan {
        CollectionKernelPlan::TiledMatMul(plan)
            if matches!(plan.dims, MatMulDims::Runtime { .. }) =>
        {
            MATMUL_CLASSES
                .iter()
                .map(|class| matmul_class_entry(&unit.entry, *class))
                .collect()
        }
        _ => vec![unit.entry.clone()],
    };
    let scan = if matches!(unit.plan, CollectionKernelPlan::Scan { .. }) {
        vec![
            scan_carries_entry(&unit.entry),
            scan_apply_entry(&unit.entry),
        ]
    } else {
        Vec::new()
    };
    classes.into_iter().chain(combine).chain(scan).collect()
}
