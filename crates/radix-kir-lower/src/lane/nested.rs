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
pub(super) fn guard_nested(body: Block, group: bool) -> Result<Block, LowerError> {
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
    guard_store_block(body)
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

fn guard_store_block(block: Block) -> Result<Block, LowerError> {
    guard_store_block_in(block, false)
}

/// `strided` is whether the block is the body of a pass the workgroup splits by
/// its stride: each cell is one thread's, so its stores need no guard.
fn guard_store_block_in(block: Block, strided: bool) -> Result<Block, LowerError> {
    let mut guarded = Vec::with_capacity(block.len());
    for statement in block {
        match statement {
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => guarded.push(Stmt::If {
                cond,
                then_block: guard_store_block_in(then_block, strided)?,
                else_block: guard_store_block_in(else_block, strided)?,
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
                    body: guard_store_block_in(body, pass_is_strided)?,
                });
            }
            Stmt::Loop { body } => guarded.push(Stmt::Loop {
                body: guard_store_block_in(body, strided)?,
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
            } => guarded.push(Stmt::If {
                cond: Expr::compare(CompareOp::Eq, expr::thread_x(), expr::lit_u32(0)),
                then_block: vec![store],
                else_block: Vec::new(),
            }),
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
