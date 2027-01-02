//! Grouped virtual reductions over checked positional keys.

use super::*;
use radix_kir::build::ScratchRef;

/// Validate direct positional group keys against the virtual domain extents.
/// Reject expression keys, duplicate axes, and undersized output extents.
fn positional_group_axes(group: &crate::scan::ScanGroup, extents: &[u64]) -> Option<Vec<usize>> {
    if group.axes.is_empty() {
        return None;
    }
    let mut used = vec![false; extents.len()];
    let mut axes = Vec::with_capacity(group.axes.len());
    for key in &group.axes {
        if key.min != 0 || !key.block.is_empty() || key.coords.len() != extents.len() {
            return None;
        }
        let mut expr = &key.value;
        while let Expr::Convert { value, .. } = expr {
            expr = value;
        }
        let Expr::Var(var) = expr else { return None };
        let axis = key.coords.iter().position(|coord| coord == var)?;
        if used[axis] || key.extent < extents[axis] {
            return None;
        }
        used[axis] = true;
        axes.push(axis);
    }
    Some(axes)
}

/// Identify the only ungrouped source axis. Reject expression keys and aliases:
/// the source checker admits only the named positions for a space group.
fn remaining_axis(group: &crate::scan::ScanGroup, extents: &[u64]) -> Option<usize> {
    let grouped = positional_group_axes(group, extents)?;
    let mut used = vec![false; extents.len()];
    for axis in grouped {
        used[axis] = true;
    }
    let mut free = used
        .iter()
        .enumerate()
        .filter(|(_, used)| !**used)
        .map(|(axis, _)| axis);
    let axis = free.next()?;
    free.next().is_none().then_some(axis)
}

/// Compare two seen scores, breaking ties by original dense ordinal.
pub(super) fn better(
    op: FoldOp,
    ty: ScalarType,
    value: Expr,
    ordinal: Expr,
    old: Expr,
    old_ordinal: Expr,
) -> Expr {
    let greater = if op == FoldOp::ArgMax {
        lt(old.clone(), value.clone())
    } else {
        lt(value.clone(), old.clone())
    };
    let tied = eq(value.clone(), old.clone());
    let tied = if ty.is_float() {
        or(
            tied,
            and(
                ne(value.clone(), value.clone()),
                ne(old.clone(), old.clone()),
            ),
        )
    } else {
        tied
    };
    let better = or(greater, and(tied, lt(ordinal, old_ordinal)));
    if ty.is_float() {
        let value_nan = ne(value.clone(), value);
        let old_nan = ne(old.clone(), old);
        or(
            and(not(value_nan.clone()), old_nan.clone()),
            and(eq(value_nan, old_nan), better),
        )
    } else {
        better
    }
}

/// One lane walks each chunk; a second stage combines per-bucket partials.
/// `terms` and `membership` were produced with the predicate guarding the term.
pub(super) fn build_virtual_grouped_arg(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    terms: Option<&ScratchRef>,
    membership: Option<&ScratchRef>,
    compute: ScalarType,
    count: u64,
) -> Result<(), LowerError> {
    use crate::scan::{BLOCK, SUMMARY_SLOTS, coordinates_over, group_bucket};
    let refuse = |recipe| LowerError::NotYet { recipe };
    let domain = spec
        .virtual_domain
        .as_ref()
        .ok_or_else(|| refuse("missing virtual domain"))?;
    if !matches!(spec.out_index, OutIndex::Const(0)) {
        return Err(refuse(
            "virtual arg group with a nonzero or indirect output",
        ));
    }
    let group = spec
        .group
        .as_ref()
        .ok_or_else(|| refuse("missing virtual group"))?;
    let axis = remaining_axis(group, &domain.extents)
        .ok_or_else(|| refuse("virtual arg group is not a direct positional key"))?;
    if !spec.group_captures.is_empty() {
        return Err(refuse("virtual arg group captures"));
    }
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |n, a| n.checked_mul(a.extent))
        .filter(|n| *n > 0)
        .ok_or_else(|| refuse("invalid virtual arg group extent"))?;
    if groups > radix_kir::program::INDEX_LIMIT {
        return Err(refuse("virtual arg group extent exceeds index limit"));
    }
    let presence = domain
        .result_presence
        .as_ref()
        .ok_or_else(|| refuse("virtual arg group without presence"))?;
    let fallback = match spec.group_empty {
        Some(value)
            if value.is_finite()
                && value.fract() == 0.0
                && value.abs() <= 9_007_199_254_740_992.0
                && match spec.output_elem {
                    ScalarType::I32 => value >= i32::MIN as f64 && value <= i32::MAX as f64,
                    ScalarType::U32 => value >= 0.0 && value <= u32::MAX as f64,
                    ScalarType::I64 => true,
                    ScalarType::U64 => value >= 0.0,
                    _ => false,
                } =>
        {
            Some(lit_int(spec.output_elem, value as i128))
        }
        Some(_) => {
            return Err(refuse(
                "virtual arg group fallback outside exact integer range",
            ));
        }
        None => None,
    };
    let stride = domain.extents[axis + 1..]
        .iter()
        .try_fold(1u64, |n, extent| n.checked_mul(*extent))
        .ok_or_else(|| refuse("virtual arg group stride overflow"))?;
    let extent = domain.extents[axis];
    let chunks = if count == 0 {
        0
    } else {
        count.div_ceil(BLOCK.max(count.saturating_mul(groups).div_ceil(SUMMARY_SLOTS)))
    };
    let block = if chunks == 0 {
        0
    } else {
        BLOCK.max(count.saturating_mul(groups).div_ceil(SUMMARY_SLOTS))
    };
    let slots = chunks
        .checked_mul(groups)
        .ok_or_else(|| refuse("virtual arg group scratch overflow"))?;
    if slots > radix_kir::program::INDEX_LIMIT || block > u64::from(u32::MAX) {
        return Err(refuse("virtual arg group scratch exceeds index limit"));
    }
    let stage = StageSpan::First {
        reason: SpanReason::Staged,
    };
    let lanes = u64::from(GRID_LANES);
    let lane = |k: &mut KernelBuilder| {
        k.bind(add(
            mul(convert(group_x(), ScalarType::U64), lit_u64(lanes)),
            convert(thread_x(), ScalarType::U64),
        ))
    };
    if chunks > 0 {
        let terms = terms.ok_or_else(|| refuse("virtual arg group terms missing"))?;
        let membership =
            membership.ok_or_else(|| refuse("virtual arg group membership missing"))?;
        let partials = program.scratch(
            "virtual_group_scores",
            compute,
            Size::lit(slots),
            ScratchInit::Undefined,
        );
        let winners = program.scratch(
            "virtual_group_winners",
            ScalarType::U64,
            Size::lit(slots),
            ScratchInit::Undefined,
        );
        let seen = program.scratch(
            "virtual_group_seen",
            ScalarType::U32,
            Size::lit(slots),
            ScratchInit::Undefined,
        );
        let mut init = KernelBuilder::new(&format!("{}.virtual_group_init", spec.name));
        let i = lane(&mut init);
        init.if_then(lt(i.clone(), lit_u64(slots)), |k| {
            k.store(
                partials.at(i.clone()),
                identity(FoldOp::Sum, compute).unwrap_or_else(|| lit_u64(0)),
            );
            k.store(winners.at(i.clone()), lit_u64(0));
            k.store(seen.at(i.clone()), lit_u32(0));
        });
        program.stage(
            init.finish(),
            Launch::linear(Size::lit(lanes), Size::lit(slots.div_ceil(lanes))),
        );
        program.span(stage.clone());
        let mut chunk = KernelBuilder::new(&format!("{}.virtual_group_chunks", spec.name));
        let c = lane(&mut chunk);
        let extents: Vec<_> = domain.extents.iter().copied().map(lit_u64).collect();
        chunk.if_then(lt(c.clone(), lit_u64(chunks)), |k| {
            let base = k.bind(mul(c.clone(), lit_u64(block)));
            let left = sub(lit_u64(count), base.clone());
            let len = convert(
                select(lt(lit_u64(block), left.clone()), lit_u64(block), left),
                ScalarType::U32,
            );
            k.for_range(lit_u32(0), len, Size::lit(1), |k, step| {
                let pos = k.bind(add(base.clone(), convert(step, ScalarType::U64)));
                k.if_then(ne(membership.load(pos.clone()), lit_u32(0)), |k| {
                    let coords = coordinates_over(&extents, &pos);
                    let bucket = group_bucket(k, group, &coords);
                    let slot = k.bind(add(mul(c.clone(), lit_u64(groups)), bucket));
                    let value = k.bind(terms.load(pos.clone()));
                    let has = ne(seen.load(slot.clone()), lit_u32(0));
                    let wins = or(
                        not(has),
                        better(
                            spec.op,
                            compute,
                            value.clone(),
                            pos.clone(),
                            partials.load(slot.clone()),
                            winners.load(slot.clone()),
                        ),
                    );
                    k.if_then(wins, |k| {
                        k.store(partials.at(slot.clone()), value);
                        k.store(winners.at(slot.clone()), pos);
                        k.store(seen.at(slot), lit_u32(1));
                    });
                });
            });
        });
        program.stage(
            chunk.finish(),
            Launch::linear(Size::lit(lanes), Size::lit(chunks.div_ceil(lanes))),
        );
        program.span(stage.clone());
        let mut combine = KernelBuilder::new(&format!("{}.virtual_group_combine", spec.name));
        let out = combine.buffer(&spec.output, spec.output_elem, Access::Write);
        let present = combine.buffer(presence, ScalarType::U32, Access::Write);
        let bucket = lane(&mut combine);
        combine.if_then(lt(bucket.clone(), lit_u64(groups)), |k| {
            let score = k.var(
                compute,
                identity(FoldOp::Sum, compute).unwrap_or_else(|| lit_u64(0)),
            );
            let winner = k.var(ScalarType::U64, lit_u64(0));
            let observed = k.var(ScalarType::U32, lit_u32(0));
            k.for_range(lit_u32(0), lit_u32(chunks as u32), Size::lit(1), |k, c| {
                let slot = k.bind(add(
                    mul(convert(c, ScalarType::U64), lit_u64(groups)),
                    bucket.clone(),
                ));
                k.if_then(ne(seen.load(slot.clone()), lit_u32(0)), |k| {
                    let value = partials.load(slot.clone());
                    let ordinal = winners.load(slot);
                    let wins = or(
                        eq(observed.get(), lit_u32(0)),
                        better(
                            spec.op,
                            compute,
                            value.clone(),
                            ordinal.clone(),
                            score.get(),
                            winner.get(),
                        ),
                    );
                    k.if_then(wins, |k| {
                        k.assign(score, value);
                        k.assign(winner, ordinal);
                        k.assign(observed, lit_u32(1));
                    });
                });
            });
            k.if_else(
                ne(observed.get(), lit_u32(0)),
                |k| {
                    let coordinate = rem(div(winner.get(), lit_u64(stride)), lit_u64(extent));
                    k.store(
                        out.at(bucket.clone()),
                        stored(coordinate, ScalarType::U64, spec.output_elem),
                    );
                    k.store(present.at(bucket.clone()), lit_u32(1));
                },
                |k| {
                    k.store(
                        out.at(bucket.clone()),
                        fallback
                            .clone()
                            .unwrap_or_else(|| lit_int(spec.output_elem, 0)),
                    );
                    k.store(
                        present.at(bucket.clone()),
                        lit_u32(u32::from(fallback.is_some())),
                    );
                },
            );
        });
        program.stage(
            combine.finish(),
            Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
        );
        program.span(stage);
        return Ok(());
    }
    let mut empty = KernelBuilder::new(&format!("{}.virtual_group_empty", spec.name));
    let out = empty.buffer(&spec.output, spec.output_elem, Access::Write);
    let present = empty.buffer(presence, ScalarType::U32, Access::Write);
    let bucket = lane(&mut empty);
    empty.if_then(lt(bucket.clone(), lit_u64(groups)), |k| {
        k.store(
            out.at(bucket.clone()),
            fallback
                .clone()
                .unwrap_or_else(|| lit_int(spec.output_elem, 0)),
        );
        k.store(present.at(bucket), lit_u32(u32::from(fallback.is_some())));
    });
    program.stage(
        empty.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
    );
    program.span(stage);
    Ok(())
}

/// One lane walks each chunk into bounded per-(chunk, bucket) sum scratch; a
/// combine stage sums each bucket's chunk partials and writes `out`.
///
/// When `fused` is present, no per-point `virtual_terms` or `virtual_membership`
/// scratch is allocated: membership still guards term evaluation inside the chunk
/// loop. When staged, `terms` and `membership` were produced with the predicate
/// guarding the term.
#[allow(
    clippy::too_many_arguments,
    reason = "shares virtual reduction stage inputs with build_virtual_grouped_arg"
)]
pub(super) fn build_virtual_grouped_sum(
    spec: &GridReduceSpec,
    program: &mut ProgramBuilder,
    fused: Option<&FusedVirtual>,
    terms: Option<&ScratchRef>,
    membership: Option<&ScratchRef>,
    compute: ScalarType,
    count: u64,
) -> Result<(), LowerError> {
    use crate::scan::{BLOCK, SUMMARY_SLOTS, coordinates_over, group_bucket};
    let refuse = |recipe| LowerError::NotYet { recipe };
    let domain = spec
        .virtual_domain
        .as_ref()
        .ok_or_else(|| refuse("missing virtual domain"))?;
    if !matches!(spec.out_index, OutIndex::Const(0)) {
        return Err(refuse(
            "virtual sum group with a nonzero or indirect output",
        ));
    }
    let group = spec
        .group
        .as_ref()
        .ok_or_else(|| refuse("missing virtual group"))?;
    if positional_group_axes(group, &domain.extents).is_none() {
        return Err(refuse("virtual sum group is not a direct positional key"));
    }
    if !spec.group_captures.is_empty() {
        return Err(refuse("virtual sum group captures"));
    }
    let groups = group
        .axes
        .iter()
        .try_fold(1u64, |n, a| n.checked_mul(a.extent))
        .filter(|n| *n > 0)
        .ok_or_else(|| refuse("invalid virtual sum group extent"))?;
    if groups > radix_kir::program::INDEX_LIMIT {
        return Err(refuse("virtual sum group extent exceeds index limit"));
    }
    let zero = identity(FoldOp::Sum, compute)
        .ok_or_else(|| refuse("virtual sum group without additive identity"))?;
    let block = BLOCK.max(count.saturating_mul(groups).div_ceil(SUMMARY_SLOTS));
    let chunks = if count == 0 { 0 } else { count.div_ceil(block) };
    let slots = chunks
        .checked_mul(groups)
        .ok_or_else(|| refuse("virtual sum group scratch overflow"))?;
    if slots > radix_kir::program::INDEX_LIMIT || block > u64::from(u32::MAX) {
        return Err(refuse("virtual sum group scratch exceeds index limit"));
    }
    let stage = StageSpan::First {
        reason: SpanReason::Staged,
    };
    let lanes = u64::from(GRID_LANES);
    let lane = |k: &mut KernelBuilder| {
        k.bind(add(
            mul(convert(group_x(), ScalarType::U64), lit_u64(lanes)),
            convert(thread_x(), ScalarType::U64),
        ))
    };
    if chunks == 0 {
        let mut empty = KernelBuilder::new(&format!("{}.virtual_group_empty", spec.name));
        let out = empty.buffer(&spec.output, spec.output_elem, Access::Write);
        let bucket = lane(&mut empty);
        empty.if_then(lt(bucket.clone(), lit_u64(groups)), |k| {
            let (value, policy) = landing(spec, zero.clone(), compute);
            k.store_with(
                out.at(bucket),
                value,
                radix_kir::types::AccessWidth::W1,
                policy,
            );
        });
        program.stage(
            empty.finish(),
            Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
        );
        program.span(stage);
        return Ok(());
    }
    if fused.is_none() && (terms.is_none() || membership.is_none()) {
        return Err(refuse("virtual sum group terms missing"));
    }
    let partials = program.scratch(
        "virtual_group_partials",
        compute,
        Size::lit(slots),
        ScratchInit::Undefined,
    );
    let mut init = KernelBuilder::new(&format!("{}.virtual_group_init", spec.name));
    let i = lane(&mut init);
    init.if_then(lt(i.clone(), lit_u64(slots)), |k| {
        k.store(partials.at(i), zero.clone());
    });
    program.stage(
        init.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(slots.div_ceil(lanes))),
    );
    program.span(stage.clone());

    let mut chunk = KernelBuilder::new(&format!("{}.virtual_group_chunks", spec.name));
    if fused.is_some() {
        for capture in &domain.term.captures {
            if let TermCapture::Tensor {
                name, elem, axes, ..
            } = capture
            {
                chunk.buffer(name, *elem, Access::Read);
                for axis in axes {
                    chunk.extent(name, *axis);
                }
            }
        }
    }
    let c = lane(&mut chunk);
    let extents: Vec<_> = domain.extents.iter().copied().map(lit_u64).collect();
    chunk.if_then(lt(c.clone(), lit_u64(chunks)), |k| {
        let base = k.bind(mul(c.clone(), lit_u64(block)));
        let left = sub(lit_u64(count), base.clone());
        let len = convert(
            select(lt(lit_u64(block), left.clone()), lit_u64(block), left),
            ScalarType::U32,
        );
        k.for_range(lit_u32(0), len, Size::lit(1), |k, step| {
            let pos = k.bind(add(base.clone(), convert(step, ScalarType::U64)));
            let (value, member) = match (fused, terms, membership) {
                (Some(fused), _, _) => fused.at(&pos),
                (None, Some(terms), Some(membership)) => (
                    terms.load(pos.clone()),
                    ne(membership.load(pos.clone()), lit_u32(0)),
                ),
                _ => unreachable!("validated fused or staged terms above"),
            };
            k.if_then(member, |k| {
                let coords = coordinates_over(&extents, &pos);
                let bucket = group_bucket(k, group, &coords);
                let slot = k.bind(add(mul(c.clone(), lit_u64(groups)), bucket));
                k.store(partials.at(slot.clone()), add(partials.load(slot), value));
            });
        });
    });
    program.stage(
        chunk.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(chunks.div_ceil(lanes))),
    );
    program.span(stage.clone());

    let mut combine = KernelBuilder::new(&format!("{}.virtual_group_combine", spec.name));
    let out = combine.buffer(&spec.output, spec.output_elem, Access::Write);
    let bucket = lane(&mut combine);
    combine.if_then(lt(bucket.clone(), lit_u64(groups)), |k| {
        let acc = k.var(compute, zero.clone());
        k.for_range(lit_u32(0), lit_u32(chunks as u32), Size::lit(1), |k, c| {
            let slot = k.bind(add(
                mul(convert(c, ScalarType::U64), lit_u64(groups)),
                bucket.clone(),
            ));
            k.assign(acc, add(acc.get(), partials.load(slot)));
        });
        let (value, policy) = landing(spec, acc.get(), compute);
        k.store_with(
            out.at(bucket),
            value,
            radix_kir::types::AccessWidth::W1,
            policy,
        );
    });
    program.stage(
        combine.finish(),
        Launch::linear(Size::lit(lanes), Size::lit(groups.div_ceil(lanes))),
    );
    program.span(stage);
    Ok(())
}
