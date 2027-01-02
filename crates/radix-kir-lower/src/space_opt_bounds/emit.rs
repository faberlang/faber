//! KIR emission for free-free row-extrema preparation and tiled prefix bounds.

use super::validate::ValidatedBoundsPlan;
use super::{SpaceOptBoundsIncumbentSource, SpaceOptPrefixBoundsConfig, SpaceOptRowExtremaSlice};
use crate::space_opt_prep::SpaceOptPrepLayout;
use radix_kir::build::expr::{
    add, and, convert, div, eq, ge, group_size_x, group_x, gt, le, lit_int, lit_u32, load, lt, mul,
    or, rem, scratch_at, select, sub, thread_x,
};
use radix_kir::build::{BufferRef, KernelBuilder, Local};
use radix_kir::{Expr, Launch, ScalarType, Size, SpanReason, Stage, StageSpan, StageWork};
use radix_mir::{MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan};

fn linear_lane_id(k: &mut KernelBuilder, index_scalar: ScalarType) -> Expr {
    if index_scalar == ScalarType::U64 {
        k.bind(add(
            mul(
                convert(group_x(), ScalarType::U64),
                convert(group_size_x(), ScalarType::U64),
            ),
            convert(thread_x(), ScalarType::U64),
        ))
    } else {
        k.bind(add(mul(group_x(), group_size_x()), thread_x()))
    }
}

fn lit_idx(index_scalar: ScalarType, val: u64) -> Expr {
    lit_int(index_scalar, i128::from(val))
}

fn load_scratch_as(
    k: &mut KernelBuilder,
    scratch_name: &str,
    index: Expr,
    src_scalar: ScalarType,
    dst_scalar: ScalarType,
) -> Expr {
    let raw = load(scratch_at(scratch_name, index));
    if src_scalar == dst_scalar {
        k.bind(raw)
    } else {
        k.bind(convert(raw, dst_scalar))
    }
}

fn add_into_acc(k: &mut KernelBuilder, acc: Local, term: Expr, acc_scalar: ScalarType) {
    let sum = add(acc.get(), term);
    let assigned = if acc_scalar == ScalarType::I32 {
        convert(sum, ScalarType::I32)
    } else {
        sum
    };
    k.assign(acc, assigned);
}

fn extremum_better(op: MirDeviceSpaceExtremumOp, candidate: Expr, current: Expr) -> Expr {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => lt(candidate, current),
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => gt(candidate, current),
    }
}

fn emit_row_extrema_slice_chain(
    k: &mut KernelBuilder,
    op: MirDeviceSpaceExtremumOp,
    factor_scratch_name: &str,
    slices: &[SpaceOptRowExtremaSlice],
    index_scalar: ScalarType,
    gid: &Expr,
    best: Local,
) {
    let Some((first, rest)) = slices.split_first() else {
        return;
    };
    if rest.is_empty() {
        emit_row_extrema_slice_body(k, op, factor_scratch_name, first, index_scalar, gid, best);
        return;
    }

    let end = first.row_extrema_offset_cells + first.left_extent;
    k.if_else(
        lt(gid.clone(), lit_idx(index_scalar, end)),
        |then_k| {
            emit_row_extrema_slice_body(
                then_k,
                op,
                factor_scratch_name,
                first,
                index_scalar,
                gid,
                best,
            );
        },
        |else_k| {
            emit_row_extrema_slice_chain(
                else_k,
                op,
                factor_scratch_name,
                rest,
                index_scalar,
                gid,
                best,
            );
        },
    );
}

fn emit_row_extrema_slice_body(
    k: &mut KernelBuilder,
    op: MirDeviceSpaceExtremumOp,
    factor_scratch_name: &str,
    slice: &SpaceOptRowExtremaSlice,
    index_scalar: ScalarType,
    gid: &Expr,
    best: Local,
) {
    let x = k.bind(sub(
        gid.clone(),
        lit_idx(index_scalar, slice.row_extrema_offset_cells),
    ));
    let base = k.bind(add(
        lit_idx(index_scalar, slice.pair_offset_cells),
        mul(x, lit_idx(index_scalar, slice.right_extent)),
    ));
    let first_val = k.bind(load(scratch_at(factor_scratch_name, base.clone())));
    k.assign(best, first_val);
    if slice.right_extent > 1 {
        k.for_range(
            lit_idx(index_scalar, 1),
            lit_idx(index_scalar, slice.right_extent),
            Size::lit(1),
            |loop_k, y| {
                let cand = loop_k.bind(load(scratch_at(factor_scratch_name, add(base.clone(), y))));
                let cond = extremum_better(op, cand.clone(), best.get());
                loop_k.assign(best, select(cond, cand, best.get()));
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_row_extrema_stage(
    config: &SpaceOptPrefixBoundsConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
    validated: &ValidatedBoundsPlan,
    cell_scalar: ScalarType,
    index_scalar: ScalarType,
    wg_x: u32,
    grid_x: u64,
) -> Stage {
    let mut k = KernelBuilder::new(&format!("{}.row_extrema", config.prep_config.program_name));
    k.lane_domain();
    let gid = linear_lane_id(&mut k, index_scalar);
    let limit = lit_idx(index_scalar, validated.row_extrema_cells);

    k.if_then(lt(gid.clone(), limit), |guarded| {
        let best = guarded.declare(cell_scalar);
        emit_row_extrema_slice_chain(
            guarded,
            plan.op,
            &prep_layout.scratch_name,
            &validated.row_extrema_slices,
            index_scalar,
            &gid,
            best,
        );
        guarded.store(
            scratch_at(&config.row_extrema_scratch_name, gid.clone()),
            best.get(),
        );
    });

    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(grid_x)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}

struct PrefixBoundsEmitter<'a> {
    plan: &'a MirDeviceSpaceFactorPlan,
    prep_layout: &'a SpaceOptPrepLayout,
    validated: &'a ValidatedBoundsPlan,
    row_extrema_scratch_name: &'a str,
    split_depth: usize,
    cell_scalar: ScalarType,
    acc_scalar: ScalarType,
    index_scalar: ScalarType,
}

impl<'a> PrefixBoundsEmitter<'a> {
    fn unary_offset(&self, axis: usize) -> Option<u64> {
        let axis_u32 = u32::try_from(axis).ok()?;
        self.prep_layout
            .unary_slices
            .iter()
            .find(|u| u.axis == axis_u32)
            .map(|u| u.offset_cells)
    }

    fn pair_slice(&self, left: usize, right: usize) -> Option<(u64, u64)> {
        let left_u32 = u32::try_from(left).ok()?;
        let right_u32 = u32::try_from(right).ok()?;
        self.prep_layout
            .pair_slices
            .iter()
            .find(|p| p.left_axis == left_u32 && p.right_axis == right_u32)
            .map(|p| (p.offset_cells, p.right_extent))
    }

    fn row_extrema_offset(&self, left: usize, right: usize) -> Option<u64> {
        let left_u32 = u32::try_from(left).ok()?;
        let right_u32 = u32::try_from(right).ok()?;
        self.validated
            .row_extrema_slices
            .iter()
            .find(|s| s.left_axis == left_u32 && s.right_axis == right_u32)
            .map(|s| s.row_extrema_offset_cells)
    }

    fn decode_prefix_coords(&self, k: &mut KernelBuilder, global_prefix: &Expr) -> Vec<Expr> {
        let mut coords = Vec::with_capacity(self.split_depth);
        if self.split_depth == 1 {
            coords.push(global_prefix.clone());
            return coords;
        }
        let mut remainder = global_prefix.clone();
        for p in 0..(self.split_depth - 1) {
            let mut stride = 1u64;
            for &ext in &self.plan.ordered_extents[(p + 1)..self.split_depth] {
                stride = stride.saturating_mul(ext);
            }
            let stride_expr = lit_idx(self.index_scalar, stride);
            let coord = k.bind(div(remainder.clone(), stride_expr.clone()));
            remainder = k.bind(rem(remainder, stride_expr));
            coords.push(coord);
        }
        coords.push(remainder);
        coords
    }

    fn emit_fixed_cost(&self, k: &mut KernelBuilder, coords: &[Expr]) -> Local {
        let const_val = load_scratch_as(
            k,
            &self.prep_layout.scratch_name,
            lit_idx(self.index_scalar, self.prep_layout.constant_offset),
            self.cell_scalar,
            self.acc_scalar,
        );
        let acc = k.var(self.acc_scalar, const_val);
        for p in 0..self.split_depth {
            if let Some(u_off) = self.unary_offset(p) {
                let idx = add(lit_idx(self.index_scalar, u_off), coords[p].clone());
                let term = load_scratch_as(
                    k,
                    &self.prep_layout.scratch_name,
                    idx,
                    self.cell_scalar,
                    self.acc_scalar,
                );
                add_into_acc(k, acc, term, self.acc_scalar);
            }
            for q in (p + 1)..self.split_depth {
                if let Some((p_off, right_ext)) = self.pair_slice(p, q) {
                    let idx = add(
                        lit_idx(self.index_scalar, p_off),
                        add(
                            mul(coords[p].clone(), lit_idx(self.index_scalar, right_ext)),
                            coords[q].clone(),
                        ),
                    );
                    let term = load_scratch_as(
                        k,
                        &self.prep_layout.scratch_name,
                        idx,
                        self.cell_scalar,
                        self.acc_scalar,
                    );
                    add_into_acc(k, acc, term, self.acc_scalar);
                }
            }
        }
        acc
    }

    fn eval_free_axis_candidate(
        &self,
        k: &mut KernelBuilder,
        free_axis: usize,
        ext_i: u64,
        x: &Expr,
        coords: &[Expr],
    ) -> Expr {
        let init = if let Some(u_off) = self.unary_offset(free_axis) {
            let idx = add(lit_idx(self.index_scalar, u_off), x.clone());
            load_scratch_as(
                k,
                &self.prep_layout.scratch_name,
                idx,
                self.cell_scalar,
                self.acc_scalar,
            )
        } else {
            lit_int(self.acc_scalar, 0)
        };
        let contrib = k.var(self.acc_scalar, init);

        for (p, coord_p) in coords.iter().enumerate() {
            if let Some((p_off, _)) = self.pair_slice(p, free_axis) {
                let idx = add(
                    lit_idx(self.index_scalar, p_off),
                    add(
                        mul(coord_p.clone(), lit_idx(self.index_scalar, ext_i)),
                        x.clone(),
                    ),
                );
                let term = load_scratch_as(
                    k,
                    &self.prep_layout.scratch_name,
                    idx,
                    self.cell_scalar,
                    self.acc_scalar,
                );
                add_into_acc(k, contrib, term, self.acc_scalar);
            }
        }

        let rank = self.plan.ordered_extents.len();
        for j in (free_axis + 1)..rank {
            if let Some(re_off) = self.row_extrema_offset(free_axis, j) {
                let idx = add(lit_idx(self.index_scalar, re_off), x.clone());
                let term = load_scratch_as(
                    k,
                    self.row_extrema_scratch_name,
                    idx,
                    self.cell_scalar,
                    self.acc_scalar,
                );
                add_into_acc(k, contrib, term, self.acc_scalar);
            }
        }
        contrib.get()
    }

    fn emit_free_axes_into(&self, k: &mut KernelBuilder, total_bound: Local, coords: &[Expr]) {
        let rank = self.plan.ordered_extents.len();
        for i in self.split_depth..rank {
            let ext_i = self.plan.ordered_extents[i];
            let first_x = lit_idx(self.index_scalar, 0);
            let first_val = self.eval_free_axis_candidate(k, i, ext_i, &first_x, coords);
            let axis_best = k.var(self.acc_scalar, first_val);
            if ext_i > 1 {
                k.for_range(
                    lit_idx(self.index_scalar, 1),
                    lit_idx(self.index_scalar, ext_i),
                    Size::lit(1),
                    |loop_k, x| {
                        let cand = self.eval_free_axis_candidate(loop_k, i, ext_i, &x, coords);
                        let cond = extremum_better(self.plan.op, cand.clone(), axis_best.get());
                        loop_k.assign(axis_best, select(cond, cand, axis_best.get()));
                    },
                );
            }
            add_into_acc(k, total_bound, axis_best.get(), self.acc_scalar);
        }
    }

    fn emit_domain_body(
        &self,
        k: &mut KernelBuilder,
        slot: &Expr,
        prefix_offset: &Expr,
        incumbent_valid: &Expr,
        incumbent_score: &Expr,
        flags_out: &BufferRef,
        bounds_out: Option<&BufferRef>,
    ) {
        let global_prefix = k.bind(add(prefix_offset.clone(), slot.clone()));
        let coords = self.decode_prefix_coords(k, &global_prefix);
        let total_bound = self.emit_fixed_cost(k, &coords);
        self.emit_free_axes_into(k, total_bound, &coords);

        let bound_keep = match self.plan.op {
            MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => {
                le(total_bound.get(), incumbent_score.clone())
            }
            MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => {
                ge(total_bound.get(), incumbent_score.clone())
            }
        };
        let keep = or(eq(incumbent_valid.clone(), lit_u32(0)), bound_keep);
        let flag = k.bind(select(keep, lit_u32(1), lit_u32(0)));
        k.store(flags_out.at(slot.clone()), flag);
        if let Some(bounds_buf) = bounds_out {
            k.store(bounds_buf.at(slot.clone()), total_bound.get());
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_prefix_bounds_stage(
    config: &SpaceOptPrefixBoundsConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
    validated: &ValidatedBoundsPlan,
    cell_scalar: ScalarType,
    acc_scalar: ScalarType,
    index_scalar: ScalarType,
    wg_x: u32,
    grid_x: u64,
) -> Stage {
    let mut k = KernelBuilder::new(&format!(
        "{}.prefix_bounds",
        config.prep_config.program_name
    ));
    k.lane_domain();

    let flags_out = k.buffer(
        &config.flags_output_name,
        ScalarType::U32,
        radix_kir::Access::Write,
    );
    let bounds_out = config
        .bounds_output_name
        .as_ref()
        .map(|name| k.buffer(name, acc_scalar, radix_kir::Access::Write));
    let prefix_offset = k.scalar(&config.prefix_offset_param, index_scalar);
    enum BoundIncumbent {
        Scalars { valid: Expr, score: Expr },
        Buffers { valid: BufferRef, score: BufferRef },
    }
    let incumbent_handle = match config.incumbent_source() {
        SpaceOptBoundsIncumbentSource::ScalarParams {
            valid_param,
            score_param,
        } => BoundIncumbent::Scalars {
            valid: k.scalar(&valid_param, ScalarType::U32),
            score: k.scalar(&score_param, acc_scalar),
        },
        SpaceOptBoundsIncumbentSource::Buffers {
            valid_buf,
            score_buf,
        } => BoundIncumbent::Buffers {
            valid: k.buffer(&valid_buf, ScalarType::U32, radix_kir::Access::Read),
            score: k.buffer(&score_buf, acc_scalar, radix_kir::Access::Read),
        },
    };

    let slot = linear_lane_id(&mut k, index_scalar);
    let tile_limit = lit_idx(index_scalar, config.tile_len);
    let total_prefixes_expr = lit_idx(index_scalar, validated.total_prefixes);

    let emitter = PrefixBoundsEmitter {
        plan,
        prep_layout,
        validated,
        row_extrema_scratch_name: &config.row_extrema_scratch_name,
        split_depth: config.split_depth,
        cell_scalar,
        acc_scalar,
        index_scalar,
    };

    k.if_then(lt(slot.clone(), tile_limit), |tile_k| {
        let in_domain = and(
            lt(prefix_offset.clone(), total_prefixes_expr.clone()),
            lt(
                slot.clone(),
                sub(total_prefixes_expr, prefix_offset.clone()),
            ),
        );
        tile_k.if_else(
            in_domain,
            |domain_k| {
                let (incumbent_valid, incumbent_score) = match &incumbent_handle {
                    BoundIncumbent::Scalars { valid, score } => (valid.clone(), score.clone()),
                    BoundIncumbent::Buffers { valid, score } => (
                        domain_k.bind(valid.load(lit_u32(0))),
                        domain_k.bind(score.load(lit_u32(0))),
                    ),
                };
                emitter.emit_domain_body(
                    domain_k,
                    &slot,
                    &prefix_offset,
                    &incumbent_valid,
                    &incumbent_score,
                    &flags_out,
                    bounds_out.as_ref(),
                );
            },
            |tail_k| {
                tail_k.store(flags_out.at(slot.clone()), lit_u32(0));
            },
        );
    });

    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(grid_x)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}
