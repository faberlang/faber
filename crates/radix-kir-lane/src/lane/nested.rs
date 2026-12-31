//! Cooperative nested lane reduction lowering.
//!
//! Each nested site emits one [`radix_kir::Stmt::Fold`] over the whole source
//! (the fold's count is the product of the source's extents), in the
//! workgroup scope on a GPU and serially on Cranelift, in the plan's defined
//! order. The site's term is the source element, a pure function term lowered
//! inline into the fold's element expression, or a function term that branches,
//! binds statements or can fault: that one runs in a terms stage before the
//! fold, writing its value per element into a scratch partitioned by the outer
//! lane coordinate, and the fold reads that scratch. Function terms may bind
//! captures, coordinates and the element. An inline term body carried by the
//! reduction itself is still refused. Buffer stores stay guarded to thread 0:
//! each workgroup computes the same result for its outer coordinate, so one
//! writer preserves disjoint output coordinates. Grouping, and plans without a
//! nested site, are refused.
//! Signed-zero ties of an ordered fold follow source order: the defined
//! order's partials meet elements in source order and combine first to last.

use super::LaneKernel;
use crate::grid_recipe::{bound_extents, extents_are_the_sources};
use crate::product_recipe::{Slot, slot_of_operand};
use crate::{LowerError, RefusalClass};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, Block, CompareOp, Expr, Place, Stmt};
use radix_mir::{
    MirConstant, MirFilumForm, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocalId, MirOperand, MirPlaceBase, MirReduceOp, MirStatementKind,
};
use std::collections::HashSet;

/// Check that a nested plan contains a reduction and name the forms the
/// single-fold cooperative lowering does not support. A group region instead
/// carries zero lane sites: see [`group_preflight`].
pub(super) fn preflight(kernel: &LaneKernel<'_>, group_axes: Option<u8>) -> Result<(), LowerError> {
    if let Some(group_axes) = group_axes {
        return group_preflight(kernel, group_axes);
    }
    let function = kernel.function;
    let types = kernel.context.types.as_table();
    let mut found = false;
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let MirIntrinsic::ThreadReduce(reduction) = &call.intrinsic else {
                continue;
            };
            if reduction.form != MirFilumForm::Nested {
                continue;
            }
            found = true;
            if reduction.group.is_some() {
                return Err(unsupported("a grouped nested reduction"));
            }
            if matches!(reduction.op, MirReduceOp::Sum | MirReduceOp::Product)
                && super::types::is_d64(types, reduction.term_ty)
            {
                return Err(unsupported("a d64 nested reduction sum or product"));
            }
            if !reduction.term_body.is_empty() {
                return Err(unsupported("a nested reduction term with statements"));
            }
            if reads_a_buffer_it_writes(function, &call.args) {
                return Err(unsupported(
                    "a nested reduction in a lane body that reads a tensor it writes",
                ));
            }
            let bound = bound_extents(
                function
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter()),
                None,
                || unsupported("a nested reduction whose extents are not its source's"),
            )?;
            nested_call(
                &call.args,
                reduction.coordinates.len(),
                reduction.term_captures,
                kernel,
                &bound,
            )?;
        }
    }
    if !found {
        return Err(unsupported(
            "a nested-workgroup plan with no nested reduction",
        ));
    }
    Ok(())
}

/// The body of an authored `thread group` region runs once per outer coordinate on a
/// whole workgroup: it is workgroup-uniform, and the cooperative launch mode guards its
/// buffer stores to thread 0. It must carry no lane site, so thread reductions and
/// scans are refused by name rather than being lowered in the group body.
fn group_preflight(kernel: &LaneKernel<'_>, group_axes: u8) -> Result<(), LowerError> {
    for block in &kernel.function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            match &call.intrinsic {
                MirIntrinsic::ThreadReduce(reduction) => {
                    let form = if reduction.ordered {
                        "a thread group region containing an ordered reduction"
                    } else if reduction.group.is_some() {
                        "a thread group region containing a nested lane reduction"
                    } else if reduction.form == MirFilumForm::Nested {
                        group_fold_checks(kernel, group_axes, reduction, &call.args)?;
                        continue;
                    } else {
                        "a thread group region containing a lane reduction"
                    };
                    return Err(unsupported(form));
                }
                MirIntrinsic::Scan(scan) if scan.ordered => {
                    return Err(unsupported(
                        "a thread group region containing a nested ordered scan",
                    ));
                }
                MirIntrinsic::Scan(_) => {
                    return Err(unsupported(
                        "a thread group region containing a nested lane scan",
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// The suffix a strict-prefix group's fold covers: `(G, R)`, or `None` for a full-rank
/// group, whose body may carry no fold.
pub(super) fn group_suffix(kernel: &LaneKernel<'_>, group_axes: u8) -> Option<(u8, u8)> {
    (group_axes < kernel.rank).then_some((group_axes, kernel.rank))
}

/// Rows folded per workgroup when scheduling a pure-reduce strict-prefix
/// `thread group` body onto `FoldScope::Subgroup`, or `None` when `target`
/// does not qualify (Cranelift, missing `Feature::SubgroupFold`, scalar
/// subgroup width, or incompatible `gemv::rows_per_group` geometry).
pub(super) fn subgroup_rows_per_group(target: &radix_kir::Target) -> Option<u32> {
    if target.kind == radix_kir::TargetKind::Cranelift
        || !target.supports(radix_kir::Feature::SubgroupFold)
        || target.subgroup_width <= 1
    {
        return None;
    }
    crate::gemv::rows_per_group(target)
}

/// Whether a strict-prefix `thread group` body (`group_axes < kernel.rank`) is
/// eligible for automatic 4-rows/workgroup `FoldScope::Subgroup` scheduling:
///
/// 1. The body has a structured form with no loops (no workgroup-strided
///    `for ... thread lane` pass requiring a barrier or shared memory).
/// 2. Every cooperative operation is an unordered, ungrouped `Nested`
///    `ThreadReduce` fold in top-level (non-branch) control, and there is at
///    least one such fold.
/// 3. There are no direct `Call` statements (which could hide loops, barriers,
///    or non-outer stores).
/// 4. Every storage-buffer write targets the outer coordinate
///    (`GlobalInvocationX`) with a single index projection (no cross-subgroup
///    write hazard).
pub(super) fn subgroup_eligible_group(kernel: &LaneKernel<'_>, group_axes: u8) -> bool {
    if group_axes == 0 || group_axes >= kernel.rank {
        return false;
    }
    let function = kernel.function;
    let Ok(region) = radix_mir::structurize::structurize(function) else {
        return false;
    };
    let mut outer_locals: HashSet<MirLocalId> = kernel
        .signature
        .builtin_inputs
        .iter()
        .filter(|input| input.builtin == radix_mir::MirKernelBuiltin::GlobalInvocationX)
        .map(|input| input.local)
        .collect();
    if outer_locals.is_empty() {
        return false;
    }
    let mut writable_buffers = HashSet::new();
    let mut all_buffers = HashSet::new();
    for resource in kernel
        .signature
        .resources_by_binding()
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
    {
        let Some(local) = resource.source_local else {
            return false;
        };
        all_buffers.insert(local);
        if resource.access != radix_mir::MirKernelResourceAccess::Read {
            if resource.source_field().is_some() {
                return false;
            }
            writable_buffers.insert(local);
        }
    }
    let mut outer_temps: HashSet<radix_mir::MirTempId> = HashSet::new();
    let mut fold_count = 0usize;
    let mut ok = true;
    let types = kernel.context.types.as_table();

    fn is_tensor_ty(types: &radix_types::TypeTable, ty: radix_mir::MirType) -> bool {
        matches!(
            types.get(super::types::resolve(types, ty)),
            radix_types::Type::Tensor(..)
        )
    }

    fn is_outer_operand(
        op: &MirOperand,
        outer_locals: &HashSet<MirLocalId>,
        outer_temps: &HashSet<radix_mir::MirTempId>,
    ) -> bool {
        match op {
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(local) => outer_locals.contains(&local),
                MirPlaceBase::Temp(temp) => outer_temps.contains(&temp),
            },
            _ => false,
        }
    }

    fn check_store_target(
        place: &radix_mir::MirPlace,
        function: &MirFunction,
        types: &radix_types::TypeTable,
        writable_buffers: &HashSet<MirLocalId>,
        all_buffers: &HashSet<MirLocalId>,
        outer_locals: &HashSet<MirLocalId>,
        outer_temps: &HashSet<radix_mir::MirTempId>,
    ) -> bool {
        if place.projections.is_empty() {
            return match place.base {
                MirPlaceBase::Local(local) => {
                    !writable_buffers.contains(&local) && !all_buffers.contains(&local)
                }
                MirPlaceBase::Temp(_) => true,
            };
        }
        match place.base {
            MirPlaceBase::Local(local) if writable_buffers.contains(&local) => {
                if place.projections.len() != 1 {
                    return false;
                }
                matches!(
                    &place.projections[0],
                    radix_mir::MirProjection::Index(op)
                        | radix_mir::MirProjection::ProvenIndex(op)
                        if is_outer_operand(op, outer_locals, outer_temps)
                )
            }
            MirPlaceBase::Local(local) => {
                if all_buffers.contains(&local) {
                    return false;
                }
                let local_ty = function.locals.iter().find(|l| l.id == local).map(|l| l.ty);
                !local_ty.is_some_and(|ty| is_tensor_ty(types, ty))
            }
            MirPlaceBase::Temp(temp) => {
                let temp_ty = function.temps.iter().find(|t| t.id == temp).map(|t| t.ty);
                temp_ty.is_some_and(|ty| !is_tensor_ty(types, ty))
            }
        }
    }

    fn touches_writable(op: &MirOperand, writable_buffers: &HashSet<MirLocalId>) -> bool {
        matches!(
            op,
            MirOperand::Place(place)
                if matches!(place.base, MirPlaceBase::Local(local) if writable_buffers.contains(&local))
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        region: &radix_mir::structurize::Region,
        in_branch: bool,
        function: &MirFunction,
        types: &radix_types::TypeTable,
        writable_buffers: &HashSet<MirLocalId>,
        all_buffers: &HashSet<MirLocalId>,
        outer_locals: &mut HashSet<MirLocalId>,
        outer_temps: &mut HashSet<radix_mir::MirTempId>,
        fold_count: &mut usize,
        ok: &mut bool,
    ) {
        use radix_mir::structurize::Region;
        if !*ok {
            return;
        }
        match region {
            Region::Seq(items) => {
                for item in items {
                    visit(
                        item,
                        in_branch,
                        function,
                        types,
                        writable_buffers,
                        all_buffers,
                        outer_locals,
                        outer_temps,
                        fold_count,
                        ok,
                    );
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                let mut then_locals = outer_locals.clone();
                let mut then_temps = outer_temps.clone();
                let before_folds = *fold_count;
                visit(
                    then_region,
                    true,
                    function,
                    types,
                    writable_buffers,
                    all_buffers,
                    &mut then_locals,
                    &mut then_temps,
                    fold_count,
                    ok,
                );
                let mut else_locals = outer_locals.clone();
                let mut else_temps = outer_temps.clone();
                visit(
                    else_region,
                    true,
                    function,
                    types,
                    writable_buffers,
                    all_buffers,
                    &mut else_locals,
                    &mut else_temps,
                    fold_count,
                    ok,
                );
                if *fold_count != before_folds {
                    *ok = false;
                    return;
                }
                outer_locals.retain(|l| then_locals.contains(l) && else_locals.contains(l));
                outer_temps.retain(|t| then_temps.contains(t) && else_temps.contains(t));
            }
            Region::Loop { .. } => {
                *ok = false;
            }
            Region::Block(id) => {
                let Some(block) = function.block_by_id(*id) else {
                    *ok = false;
                    return;
                };
                for statement in &block.statements {
                    match &statement.kind {
                        MirStatementKind::Call { .. } => {
                            *ok = false;
                            return;
                        }
                        MirStatementKind::RuntimeCall { destination, call } => {
                            let is_fold = match &call.intrinsic {
                                MirIntrinsic::ThreadReduce(reduction) => {
                                    if in_branch
                                        || reduction.form != MirFilumForm::Nested
                                        || reduction.ordered
                                        || reduction.group.is_some()
                                    {
                                        *ok = false;
                                        return;
                                    }
                                    *fold_count += 1;
                                    true
                                }
                                MirIntrinsic::Scan(_) => {
                                    *ok = false;
                                    return;
                                }
                                _ => false,
                            };
                            if !is_fold
                                && call
                                    .args
                                    .iter()
                                    .any(|arg| touches_writable(arg, writable_buffers))
                            {
                                *ok = false;
                                return;
                            }
                            if let Some(dest) = destination {
                                if !check_store_target(
                                    dest,
                                    function,
                                    types,
                                    writable_buffers,
                                    all_buffers,
                                    outer_locals,
                                    outer_temps,
                                ) {
                                    *ok = false;
                                    return;
                                }
                                if dest.projections.is_empty() {
                                    match dest.base {
                                        MirPlaceBase::Local(local) => {
                                            outer_locals.remove(&local);
                                        }
                                        MirPlaceBase::Temp(temp) => {
                                            outer_temps.remove(&temp);
                                        }
                                    }
                                }
                            }
                        }
                        MirStatementKind::Assign { place, value } => {
                            if !check_store_target(
                                place,
                                function,
                                types,
                                writable_buffers,
                                all_buffers,
                                outer_locals,
                                outer_temps,
                            ) {
                                *ok = false;
                                return;
                            }
                            if place.projections.is_empty() {
                                let copies_outer = matches!(
                                    &value.kind,
                                    radix_mir::MirValueKind::Operand(op)
                                        if is_outer_operand(op, outer_locals, outer_temps)
                                );
                                match place.base {
                                    MirPlaceBase::Local(local) => {
                                        if copies_outer {
                                            outer_locals.insert(local);
                                        } else {
                                            outer_locals.remove(&local);
                                        }
                                    }
                                    MirPlaceBase::Temp(temp) => {
                                        if copies_outer {
                                            outer_temps.insert(temp);
                                        } else {
                                            outer_temps.remove(&temp);
                                        }
                                    }
                                }
                            }
                        }
                        MirStatementKind::Construct { destination, .. } => {
                            if !check_store_target(
                                destination,
                                function,
                                types,
                                writable_buffers,
                                all_buffers,
                                outer_locals,
                                outer_temps,
                            ) {
                                *ok = false;
                                return;
                            }
                            if destination.projections.is_empty() {
                                match destination.base {
                                    MirPlaceBase::Local(local) => {
                                        outer_locals.remove(&local);
                                    }
                                    MirPlaceBase::Temp(temp) => {
                                        outer_temps.remove(&temp);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    visit(
        &region,
        false,
        function,
        types,
        &writable_buffers,
        &all_buffers,
        &mut outer_locals,
        &mut outer_temps,
        &mut fold_count,
        &mut ok,
    );
    ok && fold_count > 0
}

/// Admit one ungrouped, unordered nested fold in a strict-prefix group body: its
/// domain is the suffix `[G,R)` of the group's own source, one `GRID_REDUCE_WORKGROUP`
/// wide serial fold per row. Every other lane reduction stays refused by name.
fn group_fold_checks(
    kernel: &LaneKernel<'_>,
    group_axes: u8,
    reduction: &MirFilumReduceOp,
    args: &[MirOperand],
) -> Result<(), LowerError> {
    let Some((group_axes, rank)) = group_suffix(kernel, group_axes) else {
        return Err(unsupported(
            "a full-rank thread group region containing a nested lane reduction",
        ));
    };
    if reduction.lane_width != crate::kernel_plan::GRID_REDUCE_WORKGROUP {
        return Err(unsupported(
            "a thread group fold whose width is not the group's workgroup width",
        ));
    }
    if !reduction.term_body.is_empty() {
        return Err(unsupported(
            "a thread group fold with a term that has statements",
        ));
    }
    let function = kernel.function;
    let types = kernel.context.types.as_table();
    if matches!(reduction.op, MirReduceOp::Sum | MirReduceOp::Product)
        && super::types::is_d64(types, reduction.term_ty)
    {
        return Err(unsupported("a d64 thread group fold sum or product"));
    }
    if reads_a_buffer_it_writes(function, args) {
        return Err(unsupported(
            "a thread group fold that reads a tensor the body writes",
        ));
    }
    let bound = bound_extents(
        function
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter()),
        None,
        || unsupported("a thread group fold whose extents are not its source's"),
    )?;
    let domain = suffix_domain(
        kernel,
        args,
        group_axes,
        rank,
        reduction.coordinates.len(),
        &bound,
    )?;
    nested_call_over(
        args,
        reduction.coordinates.len(),
        reduction.term_captures,
        kernel,
        &bound,
        group_axes,
        NestedDomainSource::GroupSuffix(domain),
    )?;
    Ok(())
}

/// Whether a strict-prefix group fold's suffix axes are all statically sized
/// literals or include at least one symbolic/run-time axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SuffixDomain {
    Literal(u64),
    Symbolic,
}

/// Which domain bounds a nested reduction call's extents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NestedDomainSource {
    FullSource,
    GroupSuffix(SuffixDomain),
}

/// Validate and classify the suffix `[G, R)` of a strict-prefix `thread group`
/// fold. Returns `SuffixDomain::Literal(product)` when every suffix axis is a
/// literal (preserving static non-emptiness for `max`/`min`), or
/// `SuffixDomain::Symbolic` when any suffix axis is symbolic or run-time. Each
/// declared extent operand must match its own suffix dimension (either equal to
/// its literal dimension or bound to `(source_local, G + i)`), so same-product
/// permutations, wrong ranks, or cross-tensor extents are refused.
pub(super) fn suffix_domain(
    kernel: &LaneKernel<'_>,
    args: &[MirOperand],
    group_axes: u8,
    rank: u8,
    extent_operands: usize,
    bound: &std::collections::BTreeMap<Slot, (MirLocalId, u32)>,
) -> Result<SuffixDomain, LowerError> {
    let Some(MirOperand::Place(source)) = args.first() else {
        return Err(unsupported(
            "a thread group fold over a tensor that is not a kernel parameter",
        ));
    };
    let MirPlaceBase::Local(source_local) = &source.base else {
        return Err(unsupported(
            "a thread group fold over a tensor that is not a kernel parameter",
        ));
    };
    let domain_source = kernel
        .domain
        .and_then(|domain| {
            kernel
                .signature
                .resources_by_binding()
                .filter(|resource| {
                    matches!(
                        resource.kind,
                        radix_mir::MirKernelResourceKind::StorageBuffer
                    )
                })
                .nth(domain)
        })
        .and_then(|resource| resource.source_local);
    if domain_source != Some(*source_local) {
        return Err(unsupported(
            "a thread group fold over a tensor that is not the group's source",
        ));
    }
    if !source.projections.is_empty() {
        return Err(unsupported(
            "a thread group fold whose extents are not its source's",
        ));
    }
    let axis_extents = super::extents::tensor_axis_extents(
        kernel.function,
        kernel.context,
        Some(*source_local),
        None,
    )
    .ok_or_else(|| unsupported("a thread group fold whose extents are not its source's"))?;
    let extents = axis_extents
        .get(usize::from(group_axes)..usize::from(rank))
        .ok_or_else(|| unsupported("a thread group fold whose extents are not its source's"))?;
    if extent_operands > 0 {
        if extent_operands != extents.len() {
            return Err(unsupported(
                "a thread group fold whose extents are not its source's",
            ));
        }
        // The call is `[src, extent×R, coalesce?, capture×n, Function]`: the
        // extents lead, and `nested_call_over` takes the rest apart.
        let operands = args
            .get(1..1 + extent_operands)
            .ok_or_else(|| unsupported("a thread group fold whose extents are not its source's"))?;
        for (axis_offset, (operand, static_extent)) in operands.iter().zip(extents).enumerate() {
            let expected_axis = u32::from(group_axes)
                + u32::try_from(axis_offset)
                    .map_err(|_| super::types::impossible("a tensor axis above 255"))?;
            match operand {
                MirOperand::Constant(MirConstant::Int(literal)) => {
                    if static_extent.is_none_or(|expected| u64::try_from(*literal) != Ok(expected))
                    {
                        return Err(unsupported(
                            "a thread group fold whose extents are not its source's",
                        ));
                    }
                }
                _ => {
                    let matches_source = slot_of_operand(operand)
                        .and_then(|slot| bound.get(&slot))
                        .is_some_and(|&(tensor, axis)| {
                            tensor == *source_local && axis == expected_axis
                        });
                    if !matches_source {
                        return Err(unsupported(
                            "a thread group fold whose extents are not its source's",
                        ));
                    }
                }
            }
        }
    }
    if extents.iter().all(Option::is_some) {
        let count = extents
            .iter()
            .flatten()
            .try_fold(1_u64, |product, extent| product.checked_mul(*extent))
            .ok_or_else(|| unsupported("a thread group fold whose source has no literal suffix"))?;
        Ok(SuffixDomain::Literal(count))
    } else {
        Ok(SuffixDomain::Symbolic)
    }
}

/// One extent operand of a nested reduction call: the source's own bound
/// extent, or an integer literal whose product with its fellows is the
/// source's cell count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NestedExtent {
    /// The bound extent of axis `axis` of the source tensor.
    Bound { axis: u8 },
    /// An integer literal extent.
    Literal(u64),
}

/// A nested reduction call, taken apart: the layout is the source, one extent
/// per axis, the empty-source coalesce value, the term's captures and the
/// term's function constant (the last two only when the term is a function).
pub(super) struct NestedCall<'a> {
    /// The source tensor: a plain local parameter of the kernel.
    pub source_local: MirLocalId,
    /// One extent per axis of the fold, in order. For a rank-zero call (the
    /// reduction declares no coordinates) these are the source's own axes.
    pub extents: Vec<NestedExtent>,
    /// The value of an empty source, when the call carries one.
    pub coalesce: Option<&'a MirOperand>,
    /// The captured operands of a function term, in order.
    pub captures: &'a [MirOperand],
    /// The term helper's function constant, when the call carries one.
    pub term: Option<MirFunctionId>,
}

/// Take a nested reduction call apart: `[src, extent×rank, coalesce?,
/// capture×n, Function]`, or without the captures and the function constant
/// for an element-only term. A rank-one-or-more call's extents must be the
/// source's own; a rank-zero call's source needs a bound rank.
pub(super) fn nested_call<'a>(
    args: &'a [MirOperand],
    rank: usize,
    captures: Option<u32>,
    kernel: &LaneKernel<'_>,
    bound: &std::collections::BTreeMap<Slot, (MirLocalId, u32)>,
) -> Result<NestedCall<'a>, LowerError> {
    nested_call_over(
        args,
        rank,
        captures,
        kernel,
        bound,
        0,
        NestedDomainSource::FullSource,
    )
}

/// As [`nested_call`], for a fold over the source axes `[axis_base, axis_base + rank)`
/// bounded by `domain`.
#[allow(clippy::too_many_arguments)]
pub(super) fn nested_call_over<'a>(
    args: &'a [MirOperand],
    rank: usize,
    captures: Option<u32>,
    kernel: &LaneKernel<'_>,
    bound: &std::collections::BTreeMap<Slot, (MirLocalId, u32)>,
    axis_base: u8,
    domain: NestedDomainSource,
) -> Result<NestedCall<'a>, LowerError> {
    let Some(MirOperand::Place(source_place)) = args.first() else {
        return Err(unsupported(
            "a nested reduction over a tensor that is not a kernel parameter",
        ));
    };
    let (MirPlaceBase::Local(source_local), []) =
        (&source_place.base, source_place.projections.as_slice())
    else {
        return Err(unsupported(
            "a nested reduction over a tensor that is not a kernel parameter",
        ));
    };
    // The layout: after the source, one extent per declared axis; the coalesce
    // value, the captures and the function constant are inferred from the
    // total count, as the MIR ABI does.
    let function_term = captures.is_some();
    let captures = usize::try_from(captures.unwrap_or(0)).unwrap_or(usize::MAX);
    let tail = usize::from(function_term);
    let arity = 1 + rank + tail + captures;
    if args.len() != arity && args.len() != arity + 1 {
        return Err(super::types::internal(
            "a nested reduction call with another operand list",
        ));
    }
    let (extents_operands, rest) = args[1..].split_at(rank);
    let coalesce = (args.len() == arity + 1).then(|| &rest[0]);
    let capture_operands = if function_term {
        &rest[usize::from(coalesce.is_some())..rest.len() - 1]
    } else {
        &[]
    };
    let term = if function_term {
        let Some(MirOperand::Constant(MirConstant::Function(term))) = args.last() else {
            return Err(super::types::internal(
                "a nested reduction function term with no function constant",
            ));
        };
        Some(*term)
    } else {
        None
    };
    let extents = if rank == 0 {
        // The reduction declares no coordinates: the fold runs over the
        // source's own axes, so its type must bound their count.
        let source_rank = usize::from(
            super::extents::tensor_rank(kernel.function, kernel.context, Some(*source_local))
                .map_err(|_| unsupported("a rank-zero nested reduction over an unshaped source"))?,
        );
        let mut extents = Vec::with_capacity(source_rank);
        for axis in usize::from(axis_base)..source_rank {
            // target: KIR tensor axes are a u8
            let axis = u8::try_from(axis)
                .map_err(|_| super::types::impossible("a tensor axis above 255"))?;
            extents.push(NestedExtent::Bound { axis });
        }
        extents
    } else {
        if matches!(domain, NestedDomainSource::FullSource) {
            // The extents are the source's own: the printed program counts the
            // tensor's true shape, so a call that counts anything else is not
            // this reduction. For a strict-prefix group fold, `suffix_domain`
            // has already verified each suffix axis individually.
            let count = kernel
                .signature
                .resources_by_binding()
                .find(|resource| {
                    matches!(
                        resource.kind,
                        radix_mir::MirKernelResourceKind::StorageBuffer
                    ) && resource.source_local == Some(*source_local)
                })
                .map(|resource| resource.element_count)
                .ok_or_else(|| {
                    unsupported("a nested reduction whose extents are not its source's")
                })?;
            if !extents_are_the_sources(
                extents_operands,
                bound,
                *source_local,
                u32::from(axis_base),
                rank,
                count,
            ) {
                return Err(unsupported(
                    "a nested reduction whose extents are not its source's",
                ));
            }
        }
        extents_operands
            .iter()
            .map(|operand| match operand {
                MirOperand::Constant(MirConstant::Int(extent)) => u64::try_from(*extent)
                    .map(NestedExtent::Literal)
                    .map_err(|_| {
                        unsupported("a nested reduction whose extents are not its source's")
                    }),
                operand => {
                    let axis = slot_of_operand(operand)
                        .and_then(|slot| bound.get(&slot))
                        .filter(|(tensor, _)| *tensor == *source_local)
                        .map(|(_, axis)| *axis)
                        .ok_or_else(|| {
                            unsupported("a nested reduction whose extents are not its source's")
                        })?;
                    // target: KIR tensor axes are a u8
                    u8::try_from(axis)
                        .map(|axis| NestedExtent::Bound { axis })
                        .map_err(|_| super::types::impossible("a tensor axis above 255"))
                }
            })
            .collect::<Result<Vec<_>, LowerError>>()?
    };
    Ok(NestedCall {
        source_local: *source_local,
        extents,
        coalesce,
        captures: capture_operands,
        term,
    })
}

/// WHY: all workgroup threads evaluate a lane kernel at the same outer
/// coordinate and receive the same cooperative result, so one writer avoids
/// racing stores while preserving distinct outer-coordinate outputs.
#[cfg(test)]
pub(super) fn guard_nested(body: Block, group: bool) -> Result<Block, LowerError> {
    guard_nested_with_subgroup(body, group, None)
}

/// As [`guard_nested`], guarding non-strided buffer stores to
/// `live && (thread_x() % subgroup_width == 0)` when `subgroup_guard` is set
/// for a subgroup-scheduled pure-reduce `thread group` kernel.
pub(super) fn guard_nested_with_subgroup(
    body: Block,
    group: bool,
    subgroup_guard: Option<(u32, radix_kir::VarId)>,
) -> Result<Block, LowerError> {
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    scan_alias(&body, &mut reads, &mut writes);
    if reads.iter().any(|buffer| writes.contains(buffer)) {
        return Err(unsupported(if group {
            "a thread group body that reads a tensor it writes"
        } else {
            "a nested reduction in a lane body that reads a tensor it writes"
        }));
    }
    guard_store_block_in(body, false, subgroup_guard)
}

fn scan_alias(block: &Block, reads: &mut HashSet<String>, writes: &mut HashSet<String>) {
    for statement in block {
        match statement {
            Stmt::Store {
                target: Place::Buffer { param, .. },
                ..
            } => {
                writes.insert(param.clone());
            }
            Stmt::Atomic {
                target: Place::Buffer { param, .. },
                ..
            } => {
                reads.insert(param.clone());
                writes.insert(param.clone());
            }
            Stmt::FragLoad {
                from: Place::Buffer { param, .. },
                ..
            } => {
                reads.insert(param.clone());
            }
            Stmt::FragStore {
                to: Place::Buffer { param, .. },
                ..
            } => {
                writes.insert(param.clone());
            }
            Stmt::Scan(radix_kir::scan::Scan {
                output: Place::Buffer { param, .. },
                ..
            }) => {
                writes.insert(param.clone());
            }
            _ => {}
        }
        for expression in statement_expressions(statement) {
            inspect_expr(expression, reads);
        }
        match statement {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_alias(then_block, reads, writes);
                scan_alias(else_block, reads, writes);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => scan_alias(body, reads, writes),
            _ => {}
        }
    }
}

/// `strided` is whether the block is the body of a pass the workgroup splits by
/// its stride: each cell is one thread's, so its stores need no guard.
fn guard_store_block_in(
    block: Block,
    strided: bool,
    subgroup_guard: Option<(u32, radix_kir::VarId)>,
) -> Result<Block, LowerError> {
    let mut guarded = Vec::with_capacity(block.len());
    for statement in block {
        match statement {
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => guarded.push(Stmt::If {
                cond,
                then_block: guard_store_block_in(then_block, strided, subgroup_guard)?,
                else_block: guard_store_block_in(else_block, strided, subgroup_guard)?,
            }),
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let pass_is_strided = strided || starts_at_thread(&from);
                guarded.push(Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body: guard_store_block_in(body, pass_is_strided, subgroup_guard)?,
                });
            }
            Stmt::Loop { body } => guarded.push(Stmt::Loop {
                body: guard_store_block_in(body, strided, subgroup_guard)?,
            }),
            // A trapping store is split at its emission site so its range check
            // stays unguarded; one reaching here bypassed that helper.
            Stmt::Store {
                target: Place::Buffer { .. },
                policy: radix_kir::ir::StorePolicy::Trapping,
                ..
            } => {
                return Err(unsupported(
                    "a checked narrowing store in a lane body with a nested reduction",
                ));
            }
            store @ Stmt::Store {
                target: Place::Buffer { .. },
                ..
            } if strided => guarded.push(store),
            store @ Stmt::Store {
                target: Place::Buffer { .. },
                ..
            } => {
                let cond = match subgroup_guard {
                    Some((subgroup_width, live_var)) => {
                        let lane0 = Expr::compare(
                            CompareOp::Eq,
                            expr::rem(expr::thread_x(), expr::lit_u32(subgroup_width)),
                            expr::lit_u32(0),
                        );
                        expr::and(Expr::Var(live_var), lane0)
                    }
                    None => Expr::compare(CompareOp::Eq, expr::thread_x(), expr::lit_u32(0)),
                };
                guarded.push(Stmt::If {
                    cond,
                    then_block: vec![store],
                    else_block: Vec::new(),
                });
            }
            other => guarded.push(other),
        }
    }
    Ok(guarded)
}

/// Whether a pass's counter starts at the calling thread: the form of a
/// workgroup-strided pass (see `Body::try_group_counted_for`).
fn starts_at_thread(from: &Expr) -> bool {
    match from {
        Expr::ThreadId(_) => true,
        Expr::Convert { value, .. } => starts_at_thread(value),
        _ => false,
    }
}

fn statement_expressions(statement: &Stmt) -> Vec<&Expr> {
    match statement {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
            vec![value]
        }
        Stmt::Store { target, value, .. } => vec![target.index(), value],
        Stmt::If { cond, .. } => vec![cond],
        Stmt::For { from, to, .. } => vec![from, to],
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            let mut expressions = vec![target.index(), value];
            expressions.extend(expected.iter());
            expressions
        }
        Stmt::Fold(fold) => vec![&fold.domain.elem],
        Stmt::Scan(scan) => vec![&scan.domain.elem, scan.output.index()],
        Stmt::FragLoad { from, pitch, .. } => vec![from.index(), pitch],
        Stmt::FragStore { to, pitch, .. } => vec![to.index(), pitch],
        Stmt::Matmul2d {
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
            ..
        } => vec![a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col],
        Stmt::Fault(fault) => fault.detail.iter().collect(),
        Stmt::Var { .. }
        | Stmt::Loop { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => Vec::new(),
    }
}

fn inspect_expr(expression: &Expr, reads: &mut HashSet<String>) {
    match expression {
        Expr::Load {
            from: Place::Buffer { param, .. },
            ..
        }
        | Expr::PackedLoad {
            from: Place::Buffer { param, .. },
            ..
        } => {
            reads.insert(param.clone());
        }
        _ => {}
    }
    for child in expression.children() {
        inspect_expr(child, reads);
    }
}

/// Emit a serial pass over `[0, end)` without adding synchronization.
/// The body owns the loop variable. Callers supply any barrier they need.
pub(super) fn serial_pass(var: radix_kir::VarId, end: Expr, body: Block) -> Stmt {
    strided_pass(
        var,
        expr::lit_int(radix_kir::ScalarType::I64, 0),
        end,
        radix_kir::Size::lit(1),
        body,
    )
}

/// Construct a counted pass with an explicit starting position and stride.
/// Synchronization, if needed, belongs outside the pass.
fn strided_pass(
    var: radix_kir::VarId,
    from: Expr,
    end: Expr,
    step: radix_kir::Size,
    body: Block,
) -> Stmt {
    Stmt::For {
        var,
        from,
        to: end,
        step,
        law: None,
        body,
    }
}

/// Coordinates of `position` in row-major order over the run-time operand
/// extents. Each divisor is protected with `scan::guarded`, so an empty source
/// does not introduce a fault in the fold element expression.
pub(super) fn nested_coordinates(position: &Expr, extents: &[Expr], rank: usize) -> Vec<Expr> {
    let mut suffix = expr::lit_u64(1);
    let mut coordinates = Vec::with_capacity(extents.len());
    for extent in extents.iter().rev() {
        let coordinate = expr::rem(
            expr::div(position.clone(), crate::scan::guarded(suffix.clone())),
            crate::scan::guarded(extent.clone()),
        );
        coordinates.push(coordinate);
        suffix = Expr::arith(ArithOp::WrapMul, suffix, extent.clone());
    }
    coordinates.reverse();
    coordinates.truncate(rank);
    coordinates
}

/// Return the nested-control refusal when KIR found either barrier-uniformity
/// hazard. Other validation errors remain owned by the downstream validator.
pub(super) fn barrier_uniformity_refusal(
    errors: &[radix_kir::ValidationError],
) -> Option<LowerError> {
    errors
        .iter()
        .any(|error| matches!(error, radix_kir::ValidationError::BarrierNotUniform { .. }))
        .then(|| unsupported("a nested reduction under divergent control"))
}

fn reads_a_buffer_it_writes(function: &MirFunction, args: &[MirOperand]) -> bool {
    let Some(MirOperand::Place(source)) = args.first() else {
        return false;
    };
    let MirPlaceBase::Local(source) = source.base else {
        return false;
    };
    // The nested reduction's source is necessarily read. Refuse any store to
    // that same parameter before cooperative lowering can expose lane races.
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| match &statement.kind {
            MirStatementKind::Assign { place, .. }
            | MirStatementKind::Construct {
                destination: place, ..
            }
            | MirStatementKind::RuntimeCall {
                destination: Some(place),
                ..
            }
            | MirStatementKind::Call {
                destination: Some(place),
                ..
            } => matches!(place.base, MirPlaceBase::Local(local) if local == source),
            _ => false,
        })
}

/// Name a nested-reduction refusal by the construct it does not lower.
fn unsupported(form: &str) -> LowerError {
    LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::NotYet,
    }
}

#[path = "nested_test.rs"]
mod tests;

#[cfg(test)]
#[path = "nested_half_capture_test.rs"]
mod half_capture_test;

#[cfg(test)]
#[path = "nested_group_symbolic_test.rs"]
mod group_symbolic_test;

#[cfg(test)]
#[path = "nested_group_subgroup_test.rs"]
mod group_subgroup_test;
