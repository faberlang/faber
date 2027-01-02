//! Host factor-table construction and bounded-tile bound simulation (`#3108`).

use super::harness::SpaceOptReconcileError;
use super::host_eval::{
    acc_add, acc_mul, axis_values, bound_keeps, decode_coords_row_major, decode_tensor_capture,
    eval_mir_terms_host, evaluate_point_direct, extremum_better, is_better, wrap_acc,
};
use crate::device::space_opt_dispatch::SpaceOptInvokeInputs;
use crate::device::space_opt_dispatch::plan::SpaceOptBoundedTilePlan;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowWeight,
};
use radix_mir::{MirDeviceIntWidth, MirDeviceSpaceFactorPlan};
use std::collections::BTreeMap;

pub(super) struct BoundedSimulationOutcome {
    pub bounded_admitted_prefixes: u64,
    pub eliminated_prefixes: u64,
    pub scored_positions: Vec<u64>,
    pub excluded_positions: Vec<u64>,
    pub scored_ranges: Vec<(u64, u64)>,
    pub excluded_ranges: Vec<(u64, u64)>,
    pub uniquely_scored_count: u64,
    pub certified_exclusions_count: u64,
}

struct HostFactorTable {
    constant: i64,
    unary: Vec<Vec<i64>>,
    pairs: BTreeMap<(usize, usize), Vec<i64>>,
    row_extrema: BTreeMap<(usize, usize), Vec<i64>>,
    width: MirDeviceIntWidth,
}

fn build_host_factor_table(
    source: &SpaceOptPrepSource,
    inputs: &SpaceOptInvokeInputs<'_>,
) -> Result<HostFactorTable, SpaceOptReconcileError> {
    let plan = source.plan();
    let width = plan.accumulator_width;
    let rank = plan.ordered_extents.len();
    let domain_vals: Vec<Vec<i64>> = (0..rank).map(|a| axis_values(plan, a)).collect();

    let mut unary = vec![Vec::new(); rank];
    let mut pairs = BTreeMap::new();
    let constant;

    match source {
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names,
        } => {
            constant = eval_mir_terms_host(
                plan,
                capture_names,
                inputs,
                &plan.constant.terms,
                &[],
                width,
            )?;
            for (a, ext) in plan.ordered_extents.iter().enumerate() {
                unary[a] = vec![0i64; *ext as usize];
            }
            for u in &plan.unary {
                let a = u.axis as usize;
                for pos in 0..u.extent {
                    let ctx = [(u.axis, pos, domain_vals[a][pos as usize])];
                    unary[a][pos as usize] =
                        eval_mir_terms_host(plan, capture_names, inputs, &u.terms, &ctx, width)?;
                }
            }
            for p in &plan.pairs {
                let l = p.left_axis as usize;
                let r = p.right_axis as usize;
                let mut cells = vec![0i64; (p.left_extent * p.right_extent) as usize];
                for pl in 0..p.left_extent {
                    for pr in 0..p.right_extent {
                        let ctx = [
                            (p.left_axis, pl, domain_vals[l][pl as usize]),
                            (p.right_axis, pr, domain_vals[r][pr as usize]),
                        ];
                        cells[(pl * p.right_extent + pr) as usize] = eval_mir_terms_host(
                            plan,
                            capture_names,
                            inputs,
                            &p.terms,
                            &ctx,
                            width,
                        )?;
                    }
                }
                pairs.insert((l, r), cells);
            }
        }
        SpaceOptPrepSource::RowResiduals {
            plan,
            capture_names,
            row_extent,
            scalar_constant,
            residuals,
        } => {
            let mut c_acc = wrap_acc(*scalar_constant, width);
            for (a, ext) in plan.ordered_extents.iter().enumerate() {
                unary[a] = vec![0i64; *ext as usize];
            }
            for l in 0..rank {
                for r_axis in (l + 1)..rank {
                    let len = (plan.ordered_extents[l] * plan.ordered_extents[r_axis]) as usize;
                    pairs.insert((l, r_axis), vec![0i64; len]);
                }
            }
            for res in residuals {
                for r in 0..*row_extent {
                    let mut c_r = 0i64;
                    for &atom in &res.constant_atoms {
                        let v = match atom {
                            SpaceOptRowConstAtom::Constant(c) => wrap_acc(c, width),
                            SpaceOptRowConstAtom::RowTensorRead {
                                capture,
                                row_dim,
                                coeff,
                            } => {
                                let loaded = decode_tensor_capture(
                                    plan,
                                    capture_names,
                                    inputs,
                                    capture,
                                    r,
                                    row_dim,
                                    None,
                                )?;
                                acc_mul(loaded, coeff, width)
                            }
                        };
                        c_r = acc_add(c_r, v, width);
                    }
                    let w_r = match res.weight {
                        None | Some(SpaceOptRowWeight::Constant(1)) => 1i64,
                        Some(SpaceOptRowWeight::Constant(w)) => wrap_acc(w, width),
                        Some(SpaceOptRowWeight::RowTensorRead { capture, row_dim }) => {
                            decode_tensor_capture(
                                plan,
                                capture_names,
                                inputs,
                                capture,
                                r,
                                row_dim,
                                None,
                            )?
                        }
                    };
                    let c_sq = acc_mul(c_r, c_r, width);
                    c_acc = acc_add(c_acc, acc_mul(w_r, c_sq, width), width);

                    let mut axis_vals: Vec<Vec<i64>> = Vec::with_capacity(rank);
                    for a in 0..rank {
                        let ext = plan.ordered_extents[a] as usize;
                        let mut vals = vec![0i64; ext];
                        if let Some(atoms) = res.axis_atoms.get(&(a as u32)) {
                            for (pos, slot) in vals.iter_mut().enumerate() {
                                let x_val = domain_vals[a][pos];
                                let mut s = 0i64;
                                for &atom in atoms {
                                    let v = match atom {
                                        SpaceOptRowAtom::AxisValue { coeff } => {
                                            acc_mul(x_val, coeff, width)
                                        }
                                        SpaceOptRowAtom::AxisTensorRead {
                                            capture,
                                            row_dim,
                                            axis_dim,
                                            mode,
                                            coeff,
                                        } => {
                                            let loaded = decode_tensor_capture(
                                                plan,
                                                capture_names,
                                                inputs,
                                                capture,
                                                r,
                                                row_dim,
                                                Some((axis_dim, pos as u64, x_val, mode)),
                                            )?;
                                            acc_mul(loaded, coeff, width)
                                        }
                                    };
                                    s = acc_add(s, v, width);
                                }
                                *slot = s;
                            }
                        }
                        axis_vals.push(vals);
                    }

                    for a in 0..rank {
                        let ext = plan.ordered_extents[a] as usize;
                        for pos in 0..ext {
                            let u = axis_vals[a][pos];
                            let u_sq = acc_mul(u, u, width);
                            let two_cu = acc_mul(acc_mul(2, c_r, width), u, width);
                            let term = acc_mul(w_r, acc_add(u_sq, two_cu, width), width);
                            unary[a][pos] = acc_add(unary[a][pos], term, width);
                        }
                    }
                    for l in 0..rank {
                        for r_axis in (l + 1)..rank {
                            let le = plan.ordered_extents[l] as usize;
                            let re = plan.ordered_extents[r_axis] as usize;
                            if let Some(buf) = pairs.get_mut(&(l, r_axis)) {
                                for pl in 0..le {
                                    for pr in 0..re {
                                        let two_uv = acc_mul(
                                            acc_mul(2, axis_vals[l][pl], width),
                                            axis_vals[r_axis][pr],
                                            width,
                                        );
                                        let term = acc_mul(w_r, two_uv, width);
                                        let idx = pl * re + pr;
                                        buf[idx] = acc_add(buf[idx], term, width);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            constant = c_acc;
        }
    }

    let mut row_extrema = BTreeMap::new();
    for (&(l, r), cells) in &pairs {
        let le = plan.ordered_extents[l] as usize;
        let re = plan.ordered_extents[r] as usize;
        let mut exts = Vec::with_capacity(le);
        for x in 0..le {
            let mut best = cells[x * re];
            for y in 1..re {
                let cand = cells[x * re + y];
                if extremum_better(plan.op, cand, best) {
                    best = cand;
                }
            }
            exts.push(best);
        }
        row_extrema.insert((l, r), exts);
    }

    Ok(HostFactorTable {
        constant,
        unary,
        pairs,
        row_extrema,
        width,
    })
}

fn eval_prefix_bound(
    plan: &MirDeviceSpaceFactorPlan,
    table: &HostFactorTable,
    split_depth: usize,
    prefix_id: u64,
) -> i64 {
    let coords = decode_coords_row_major(&plan.ordered_extents[..split_depth], prefix_id);
    let w = table.width;
    let mut total = table.constant;
    for p in 0..split_depth {
        total = acc_add(total, table.unary[p][coords[p] as usize], w);
        for q in (p + 1)..split_depth {
            if let Some(cells) = table.pairs.get(&(p, q)) {
                let re = plan.ordered_extents[q] as usize;
                let idx = (coords[p] as usize) * re + (coords[q] as usize);
                total = acc_add(total, cells[idx], w);
            }
        }
    }
    let rank = plan.ordered_extents.len();
    for i in split_depth..rank {
        let ext_i = plan.ordered_extents[i] as usize;
        let eval_x = |x: usize| -> i64 {
            let mut contrib = table.unary[i][x];
            for (p, &cp) in coords.iter().enumerate() {
                if let Some(cells) = table.pairs.get(&(p, i)) {
                    contrib = acc_add(contrib, cells[(cp as usize) * ext_i + x], w);
                }
            }
            for j in (i + 1)..rank {
                if let Some(re_vec) = table.row_extrema.get(&(i, j)) {
                    contrib = acc_add(contrib, re_vec[x], w);
                }
            }
            contrib
        };
        let mut axis_best = eval_x(0);
        for x in 1..ext_i {
            let cand = eval_x(x);
            if extremum_better(plan.op, cand, axis_best) {
                axis_best = cand;
            }
        }
        total = acc_add(total, axis_best, w);
    }
    total
}

fn push_range(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    ranges.push((start, end));
}

struct PrefixScoreState<'a> {
    source: &'a SpaceOptPrepSource,
    inputs: &'a SpaceOptInvokeInputs<'a>,
    suffix_size: u64,
    collect_positions: bool,
    best: Option<(i64, u64)>,
    scored_positions: Vec<u64>,
    scored_ranges: Vec<(u64, u64)>,
    uniquely_scored_count: u64,
}

fn score_prefix_into(
    state: &mut PrefixScoreState<'_>,
    p: u64,
    is_legal: &mut Option<&mut dyn FnMut(u64) -> bool>,
) -> Result<(), SpaceOptReconcileError> {
    let plan = state.source.plan();
    let base = p * state.suffix_size;
    if state.collect_positions || is_legal.is_some() {
        for s in 0..state.suffix_size {
            let ord = base + s;
            let legal = match is_legal.as_deref_mut() {
                Some(f) => f(ord),
                None => true,
            };
            if !legal {
                continue;
            }
            state.uniquely_scored_count += 1;
            if state.collect_positions {
                state.scored_positions.push(ord);
            } else {
                push_range(&mut state.scored_ranges, ord, ord + 1);
            }
            let coords = decode_coords_row_major(&plan.ordered_extents, ord);
            let score = evaluate_point_direct(state.source, state.inputs, &coords)?;
            let replace = match state.best {
                None => true,
                Some((bs, bo)) => is_better(plan.op, score, ord, bs, bo),
            };
            if replace {
                state.best = Some((score, ord));
            }
        }
    } else {
        state.uniquely_scored_count += state.suffix_size;
        push_range(&mut state.scored_ranges, base, base + state.suffix_size);
        for s in 0..state.suffix_size {
            let ord = base + s;
            let coords = decode_coords_row_major(&plan.ordered_extents, ord);
            let score = evaluate_point_direct(state.source, state.inputs, &coords)?;
            let replace = match state.best {
                None => true,
                Some((bs, bo)) => is_better(plan.op, score, ord, bs, bo),
            };
            if replace {
                state.best = Some((score, ord));
            }
        }
    }
    Ok(())
}

pub(super) fn simulate_bounded_tiles(
    source: &SpaceOptPrepSource,
    inputs: &SpaceOptInvokeInputs<'_>,
    tile_plan: &SpaceOptBoundedTilePlan,
    mut is_legal: Option<&mut dyn FnMut(u64) -> bool>,
    collect_positions: bool,
) -> Result<BoundedSimulationOutcome, SpaceOptReconcileError> {
    let plan = source.plan();
    let table = build_host_factor_table(source, inputs)?;
    let suffix_size = tile_plan.suffix_size;

    let mut state = PrefixScoreState {
        source,
        inputs,
        suffix_size,
        collect_positions,
        best: None,
        scored_positions: Vec::new(),
        scored_ranges: Vec::new(),
        uniquely_scored_count: 0,
    };

    for p in 0..tile_plan.seed_tile_len {
        score_prefix_into(&mut state, p, &mut is_legal)?;
    }

    let mut excluded_positions = Vec::new();
    let mut excluded_ranges = Vec::new();
    let mut certified_exclusions_count = 0u64;
    let mut bounded_admitted_prefixes = 0u64;
    let mut eliminated_prefixes = 0u64;

    for t in 0..tile_plan.num_bounded_tiles {
        let offset = tile_plan.seed_tile_len + t * tile_plan.tile_len;
        let actual_len = tile_plan.tile_len.min(tile_plan.total_prefixes - offset);
        let tile_incumbent = state.best;
        let mut kept = Vec::new();

        for s in 0..actual_len {
            let p = offset + s;
            let keep = match tile_incumbent {
                None => true,
                Some((inc_score, _)) => {
                    let bound = eval_prefix_bound(plan, &table, tile_plan.split_depth, p);
                    bound_keeps(plan.op, bound, inc_score)
                }
            };
            if keep {
                bounded_admitted_prefixes += 1;
                kept.push(p);
            } else {
                eliminated_prefixes += 1;
                let base = p * suffix_size;
                if collect_positions || is_legal.is_some() {
                    for k in 0..suffix_size {
                        let ord = base + k;
                        let legal = match is_legal.as_deref_mut() {
                            Some(f) => f(ord),
                            None => true,
                        };
                        if legal {
                            certified_exclusions_count += 1;
                            if collect_positions {
                                excluded_positions.push(ord);
                            } else {
                                push_range(&mut excluded_ranges, ord, ord + 1);
                            }
                        }
                    }
                } else {
                    certified_exclusions_count += suffix_size;
                    push_range(&mut excluded_ranges, base, base + suffix_size);
                }
            }
        }

        for p in kept {
            score_prefix_into(&mut state, p, &mut is_legal)?;
        }
    }

    Ok(BoundedSimulationOutcome {
        bounded_admitted_prefixes,
        eliminated_prefixes,
        scored_positions: state.scored_positions,
        excluded_positions,
        scored_ranges: state.scored_ranges,
        excluded_ranges,
        uniquely_scored_count: state.uniquely_scored_count,
        certified_exclusions_count,
    })
}
