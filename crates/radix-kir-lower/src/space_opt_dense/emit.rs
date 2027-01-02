//! Stage 1 (`partials`) and Stage 2 (`combine`) KIR emission plus reusable
//! dense candidate comparison, coordinate decoding, and partial scratch layout.

use super::{SpaceOptDenseError, SpaceOptDenseMembership, SpaceOptPartialScratchLayout};
use crate::grid_reduce::{ArgCoords, TermCapture};
use crate::space_opt_prep::SpaceOptPrepLayout;
use radix_kir::build::expr::{
    add, and, bit_or, convert, div, eq, group_x, gt, index, lit_int, lit_u32, lit_u64, load, lt,
    mul, ne, or, rem, scratch_at, select, thread_x,
};
use radix_kir::build::{KernelBuilder, Local};
use radix_kir::ir::{ArithOp, Block, Expr, Place, Stmt, StorePolicy, VarId};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, FAULT_FATAL_ARITHMETIC, Launch, ScalarType, Size, SpanReason, Stage, StageSpan, Type,
};
use radix_mir::MirDeviceSpaceExtremumOp;
use std::collections::{BTreeSet, HashMap};

/// Parameters for building a reusable Stage 2 (`<name>.combine`) kernel.
#[derive(Debug, Clone, Copy)]
pub struct SpaceOptDenseCombineSpec<'a> {
    pub program_name: &'a str,
    pub op: MirDeviceSpaceExtremumOp,
    pub ordered_extents: &'a [u64],
    pub partial_layout: &'a SpaceOptPartialScratchLayout,
    pub output_name: &'a str,
    pub output_elem: ScalarType,
    pub output_policy: StorePolicy,
    pub arg_coords: ArgCoords,
    pub result_presence_name: Option<&'a str>,
    pub fallback: Option<i64>,
    pub combine_wg: u32,
    pub incumbent_out: Option<(&'a str, &'a str, &'a str)>,
    pub scored_count_out: Option<(&'a str, &'a str)>,
}

/// Stable extremum comparator over `(valid, score, source_ordinal)` tuples.
///
/// When `other_valid` is `None`, the candidate is already known valid (`1`).
/// Otherwise `other_valid != 0` is required so invalid or padded lanes never
/// beat valid winners (or each other). Ties strictly prefer smaller
/// `source_ordinal`.
#[must_use]
pub fn is_better_candidate(
    op: MirDeviceSpaceExtremumOp,
    other_valid: Option<&Expr>,
    other_score: &Expr,
    other_ord: &Expr,
    my_valid: &Expr,
    my_score: &Expr,
    my_ord: &Expr,
) -> Expr {
    let score_better = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => {
            lt(other_score.clone(), my_score.clone())
        }
        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => {
            gt(other_score.clone(), my_score.clone())
        }
    };
    let tie_better = and(
        eq(other_score.clone(), my_score.clone()),
        lt(other_ord.clone(), my_ord.clone()),
    );
    let beats_valid = or(
        eq(my_valid.clone(), lit_u32(0)),
        or(score_better, tie_better),
    );
    match other_valid {
        Some(valid) => and(ne(valid.clone(), lit_u32(0)), beats_valid),
        None => beats_valid,
    }
}

/// Decode a flat row-major `u64` ordinal into axis coordinate positions `0..rank`.
#[must_use]
pub fn decode_row_major_coords(k: &mut KernelBuilder, ord: &Expr, extents: &[u64]) -> Vec<Expr> {
    let rank = extents.len();
    let mut positions = vec![lit_u64(0); rank];
    let mut remaining = ord.clone();
    for axis in (0..rank).rev() {
        let ext = extents[axis];
        if axis == 0 {
            positions[0] = if ext == 1 { lit_u64(0) } else { remaining };
            break;
        }
        if ext == 1 {
            positions[axis] = lit_u64(0);
        } else {
            let ext_lit = lit_u64(ext);
            positions[axis] = k.bind(rem(remaining.clone(), ext_lit.clone()));
            remaining = k.bind(div(remaining, ext_lit));
        }
    }
    positions
}

fn load_factor_cell(
    scratch_name: &str,
    index_expr: Expr,
    cell_scalar: ScalarType,
    acc_scalar: ScalarType,
) -> Expr {
    let loaded = load(scratch_at(scratch_name, index_expr));
    if cell_scalar == acc_scalar {
        loaded
    } else {
        convert(loaded, acc_scalar)
    }
}

/// Pure, non-faulting signed `I64` addition overflow predicate (`score + term`).
fn signed_add_overflows_u32(acc: &Expr, term: &Expr) -> Expr {
    let zero = lit_int(ScalarType::I64, 0);
    let max_i64 = lit_int(ScalarType::I64, i128::from(i64::MAX));
    let min_i64 = lit_int(ScalarType::I64, i128::from(i64::MIN));
    // `WrapSub` avoids trapping under eager evaluation when `term` has the opposite sign.
    let pos_ovf = and(
        gt(term.clone(), zero.clone()),
        gt(
            acc.clone(),
            Expr::arith(ArithOp::WrapSub, max_i64, term.clone()),
        ),
    );
    let neg_ovf = and(
        lt(term.clone(), zero),
        lt(
            acc.clone(),
            Expr::arith(ArithOp::WrapSub, min_i64, term.clone()),
        ),
    );
    select(or(pos_ovf, neg_ovf), lit_u32(1), lit_u32(0))
}

pub(crate) fn gather_factored_score(
    k: &mut KernelBuilder,
    prep: &SpaceOptPrepLayout,
    positions: &[Expr],
    lane_overflow: Option<Local>,
) -> Expr {
    let acc_scalar = prep.acc_scalar;
    let sum_step = |k: &mut KernelBuilder, acc: Expr, term: Expr| -> Expr {
        if let Some(ovf_local) = lane_overflow {
            let ovf = k.bind(signed_add_overflows_u32(&acc, &term));
            k.assign(ovf_local, bit_or(ovf_local.get(), ovf));
        }
        if acc_scalar == ScalarType::I32 {
            convert(add(acc, term), ScalarType::I32)
        } else {
            Expr::arith(ArithOp::WrapAdd, acc, term)
        }
    };

    let mut score = k.bind(load_factor_cell(
        &prep.scratch_name,
        lit_u64(prep.constant_offset),
        prep.cell_scalar,
        acc_scalar,
    ));

    for u in &prep.unary_slices {
        let idx = add(lit_u64(u.offset_cells), positions[u.axis as usize].clone());
        let term = k.bind(load_factor_cell(
            &prep.scratch_name,
            idx,
            prep.cell_scalar,
            acc_scalar,
        ));
        let next = sum_step(k, score, term);
        score = k.bind(next);
    }

    for p in &prep.pair_slices {
        let pos_l = positions[p.left_axis as usize].clone();
        let pos_r = positions[p.right_axis as usize].clone();
        let pair_offset = add(mul(pos_l, lit_u64(p.right_extent)), pos_r);
        let idx = add(lit_u64(p.offset_cells), pair_offset);
        let term = k.bind(load_factor_cell(
            &prep.scratch_name,
            idx,
            prep.cell_scalar,
            acc_scalar,
        ));
        let next = sum_step(k, score, term);
        score = k.bind(next);
    }

    score
}

pub(crate) fn bind_membership_captures(k: &mut KernelBuilder, captures: &[TermCapture]) {
    let mut bound = BTreeSet::new();
    for cap in captures {
        match cap {
            TermCapture::Tensor {
                name, elem, axes, ..
            } => {
                if bound.insert(name.as_str()) {
                    k.buffer(name, *elem, Access::Read);
                }
                for axis in axes {
                    k.extent(name, *axis);
                }
            }
            TermCapture::Scalar { name, ty } => {
                if bound.insert(name.as_str()) {
                    k.scalar(name, *ty);
                }
            }
            TermCapture::Record { name, record } => {
                if bound.insert(name.as_str()) {
                    k.scalar(name, Type::Record(record.clone()));
                }
            }
        }
    }
}

fn remap_place(place: &Place, map: &HashMap<VarId, VarId>) -> Result<Place, SpaceOptDenseError> {
    Ok(match place {
        Place::Buffer { param, index } => Place::Buffer {
            param: param.clone(),
            index: Box::new(remap_expr(index, map)?),
        },
        Place::Shared { array, index } => Place::Shared {
            array: array.clone(),
            index: Box::new(remap_expr(index, map)?),
        },
        Place::Private { array, index } => Place::Private {
            array: array.clone(),
            index: Box::new(remap_expr(index, map)?),
        },
        Place::Scratch { name, index } => Place::Scratch {
            name: name.clone(),
            index: Box::new(remap_expr(index, map)?),
        },
    })
}

fn remap_expr(expr: &Expr, map: &HashMap<VarId, VarId>) -> Result<Expr, SpaceOptDenseError> {
    Ok(match expr {
        Expr::Var(v) => {
            let mapped = map
                .get(v)
                .copied()
                .ok_or(SpaceOptDenseError::InvalidMembership(
                    "unbound VarId referenced in membership expression",
                ))?;
            Expr::Var(mapped)
        }
        Expr::Unary(op, inner) => Expr::Unary(*op, Box::new(remap_expr(inner, map)?)),
        Expr::Arith(op, a, b) => Expr::Arith(
            *op,
            Box::new(remap_expr(a, map)?),
            Box::new(remap_expr(b, map)?),
        ),
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(remap_expr(a, map)?),
            Box::new(remap_expr(b, map)?),
            Box::new(remap_expr(c, map)?),
        ),
        Expr::Compare(op, a, b) => Expr::Compare(
            *op,
            Box::new(remap_expr(a, map)?),
            Box::new(remap_expr(b, map)?),
        ),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => Expr::Select {
            cond: Box::new(remap_expr(cond, map)?),
            then: Box::new(remap_expr(then, map)?),
            otherwise: Box::new(remap_expr(otherwise, map)?),
        },
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => Expr::Convert {
            value: Box::new(remap_expr(value, map)?),
            to: *to,
            policy: *policy,
            rounding: *rounding,
        },
        Expr::Math { func, args } => Expr::Math {
            func: *func,
            args: args
                .iter()
                .map(|a| remap_expr(a, map))
                .collect::<Result<Vec<_>, _>>()?,
        },
        Expr::Load { from, width, align } => Expr::Load {
            from: remap_place(from, map)?,
            width: *width,
            align: *align,
        },
        Expr::PackedLoad { from, width, align } => Expr::PackedLoad {
            from: remap_place(from, map)?,
            width: *width,
            align: *align,
        },
        Expr::IntDot {
            a,
            b,
            acc,
            a_signed,
            b_signed,
        } => Expr::IntDot {
            a: Box::new(remap_expr(a, map)?),
            b: Box::new(remap_expr(b, map)?),
            acc: Box::new(remap_expr(acc, map)?),
            a_signed: *a_signed,
            b_signed: *b_signed,
        },
        Expr::Bitcast { value, to } => Expr::Bitcast {
            value: Box::new(remap_expr(value, map)?),
            to: *to,
        },
        Expr::FloatFromBits { bits, format } => Expr::FloatFromBits {
            bits: Box::new(remap_expr(bits, map)?),
            format: *format,
        },
        Expr::FloatToBits { value, format } => Expr::FloatToBits {
            value: Box::new(remap_expr(value, map)?),
            format: *format,
        },
        Expr::Extract { vector, lane } => Expr::Extract {
            vector: Box::new(remap_expr(vector, map)?),
            lane: *lane,
        },
        Expr::Pack { lanes } => Expr::Pack {
            lanes: lanes
                .iter()
                .map(|l| remap_expr(l, map))
                .collect::<Result<Vec<_>, _>>()?,
        },
        Expr::Dot { a, b, width, order } => Expr::Dot {
            a: Box::new(remap_expr(a, map)?),
            b: Box::new(remap_expr(b, map)?),
            width: *width,
            order: *order,
        },
        Expr::MulHi(a, b) => {
            Expr::MulHi(Box::new(remap_expr(a, map)?), Box::new(remap_expr(b, map)?))
        }
        Expr::Word { op, carrier, a, b } => Expr::Word {
            op: *op,
            carrier: *carrier,
            a: Box::new(remap_expr(a, map)?),
            b: Box::new(remap_expr(b, map)?),
        },
        Expr::Overflows { op, carrier, a, b } => Expr::Overflows {
            op: *op,
            carrier: *carrier,
            a: Box::new(remap_expr(a, map)?),
            b: Box::new(remap_expr(b, map)?),
        },
        Expr::Decimal { op, args } => Expr::Decimal {
            op: *op,
            args: args
                .iter()
                .map(|a| remap_expr(a, map))
                .collect::<Result<Vec<_>, _>>()?,
        },
        other => other.clone(),
    })
}

fn remap_block(
    k: &mut KernelBuilder,
    block: &Block,
    map: &mut HashMap<VarId, VarId>,
) -> Result<Block, SpaceOptDenseError> {
    let mut out = Vec::with_capacity(block.len());
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                let value = remap_expr(value, map)?;
                let fresh = k.fresh_var();
                map.insert(*var, fresh);
                out.push(Stmt::Let { var: fresh, value });
            }
            Stmt::Var { var, ty } => {
                let fresh = k.fresh_var();
                map.insert(*var, fresh);
                out.push(Stmt::Var {
                    var: fresh,
                    ty: ty.clone(),
                });
            }
            Stmt::Assign { var, value } => {
                let value = remap_expr(value, map)?;
                let target = map
                    .get(var)
                    .copied()
                    .ok_or(SpaceOptDenseError::InvalidMembership(
                        "assignment to unbound VarId in membership predicate",
                    ))?;
                out.push(Stmt::Assign { var: target, value });
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let cond = remap_expr(cond, map)?;
                let mut then_map = map.clone();
                let mut else_map = map.clone();
                out.push(Stmt::If {
                    cond,
                    then_block: remap_block(k, then_block, &mut then_map)?,
                    else_block: remap_block(k, else_block, &mut else_map)?,
                });
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let from = remap_expr(from, map)?;
                let to = remap_expr(to, map)?;
                let mut body_map = map.clone();
                let fresh = k.fresh_var();
                body_map.insert(*var, fresh);
                out.push(Stmt::For {
                    var: fresh,
                    from,
                    to,
                    step: step.clone(),
                    law: *law,
                    body: remap_block(k, body, &mut body_map)?,
                });
            }
            Stmt::Loop { body } => {
                let mut body_map = map.clone();
                out.push(Stmt::Loop {
                    body: remap_block(k, body, &mut body_map)?,
                });
            }
            Stmt::Break => out.push(Stmt::Break),
            _ => {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "unsupported statement during membership remapping",
                ));
            }
        }
    }
    Ok(out)
}

pub(crate) fn eval_membership(
    k: &mut KernelBuilder,
    membership: &SpaceOptDenseMembership,
    positions: &[Expr],
) -> Result<Expr, SpaceOptDenseError> {
    let mut map = HashMap::with_capacity(membership.coords.len());
    for (var, pos) in membership.coords.iter().zip(positions) {
        let fresh = k.fresh_var();
        map.insert(*var, fresh);
        k.push(Stmt::Let {
            var: fresh,
            value: pos.clone(),
        });
    }
    let stmts = remap_block(k, &membership.block, &mut map)?;
    for stmt in stmts {
        k.push(stmt);
    }
    Ok(k.bind(remap_expr(&membership.value, &map)?))
}

#[allow(clippy::too_many_arguments)]
fn emit_workgroup_reduce_and_finish(
    k: &mut KernelBuilder,
    op: MirDeviceSpaceExtremumOp,
    acc_scalar: ScalarType,
    wg: u32,
    track_overflow: bool,
    lane_valid: Expr,
    lane_score: Expr,
    lane_ord: Expr,
    lane_overflow: Option<Expr>,
    on_winner: impl FnOnce(&mut KernelBuilder, Expr, Expr, Expr, Option<Expr>),
) {
    emit_workgroup_reduce_with_scored(
        k,
        op,
        acc_scalar,
        wg,
        track_overflow,
        lane_valid,
        lane_score,
        lane_ord,
        lane_overflow,
        None,
        |k, best_v, best_s, best_o, best_ovf, _| on_winner(k, best_v, best_s, best_o, best_ovf),
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_workgroup_reduce_with_scored(
    k: &mut KernelBuilder,
    op: MirDeviceSpaceExtremumOp,
    acc_scalar: ScalarType,
    wg: u32,
    track_overflow: bool,
    lane_valid: Expr,
    lane_score: Expr,
    lane_ord: Expr,
    lane_overflow: Option<Expr>,
    lane_scored: Option<Expr>,
    on_winner: impl FnOnce(&mut KernelBuilder, Expr, Expr, Expr, Option<Expr>, Option<Expr>),
) {
    if wg == 1 {
        on_winner(
            k,
            lane_valid,
            lane_score,
            lane_ord,
            lane_overflow,
            lane_scored,
        );
        return;
    }

    let wg_size = Size::lit(u64::from(wg));
    let sh_valid = k.shared("sh_valid", ScalarType::U32, wg_size.clone());
    let sh_score = k.shared("sh_score", acc_scalar, wg_size.clone());
    let sh_ord = k.shared("sh_ord", ScalarType::U64, wg_size.clone());
    let sh_ovf = track_overflow.then(|| k.shared("sh_overflow", ScalarType::U32, wg_size.clone()));
    let sh_scored = lane_scored
        .as_ref()
        .map(|_| k.shared("sh_scored", ScalarType::U64, wg_size));

    let tid = k.bind(thread_x());
    k.store(sh_valid.at(tid.clone()), lane_valid);
    k.store(sh_score.at(tid.clone()), lane_score);
    k.store(sh_ord.at(tid.clone()), lane_ord);
    if let (Some(sh_ovf), Some(lane_ovf)) = (&sh_ovf, lane_overflow) {
        k.store(sh_ovf.at(tid.clone()), lane_ovf);
    }
    if let (Some(sh_sc), Some(lane_sc)) = (&sh_scored, lane_scored) {
        k.store(sh_sc.at(tid.clone()), lane_sc);
    }

    let mut stride = wg / 2;
    while stride >= 1 {
        k.barrier();
        k.if_then(lt(tid.clone(), lit_u32(stride)), |k| {
            let peer = k.bind(index(add(tid.clone(), lit_u32(stride))));
            let my_v = k.bind(sh_valid.load(tid.clone()));
            let my_s = k.bind(sh_score.load(tid.clone()));
            let my_o = k.bind(sh_ord.load(tid.clone()));
            let other_v = k.bind(sh_valid.load(peer.clone()));
            let other_s = k.bind(sh_score.load(peer.clone()));
            let other_o = k.bind(sh_ord.load(peer.clone()));
            let wins = k.bind(is_better_candidate(
                op,
                Some(&other_v),
                &other_s,
                &other_o,
                &my_v,
                &my_s,
                &my_o,
            ));
            k.if_then(wins, |k| {
                k.store(sh_valid.at(tid.clone()), other_v);
                k.store(sh_score.at(tid.clone()), other_s);
                k.store(sh_ord.at(tid.clone()), other_o);
            });
            if let Some(sh_ovf) = &sh_ovf {
                let merged_ovf = bit_or(sh_ovf.load(tid.clone()), sh_ovf.load(peer.clone()));
                k.store(sh_ovf.at(tid.clone()), merged_ovf);
            }
            if let Some(sh_sc) = &sh_scored {
                let sum_sc =
                    Expr::arith(ArithOp::WrapAdd, sh_sc.load(tid.clone()), sh_sc.load(peer));
                k.store(sh_sc.at(tid.clone()), sum_sc);
            }
        });
        stride /= 2;
    }

    k.if_then(eq(tid, lit_u32(0)), |k| {
        let best_v = k.bind(sh_valid.load(lit_u32(0)));
        let best_s = k.bind(sh_score.load(lit_u32(0)));
        let best_o = k.bind(sh_ord.load(lit_u32(0)));
        let best_ovf = sh_ovf.as_ref().map(|sh| k.bind(sh.load(lit_u32(0))));
        let best_sc = sh_scored.as_ref().map(|sh| k.bind(sh.load(lit_u32(0))));
        on_winner(k, best_v, best_s, best_o, best_ovf, best_sc);
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_partials_stage(
    program_name: &str,
    op: MirDeviceSpaceExtremumOp,
    ordered_extents: &[u64],
    prep_layout: &SpaceOptPrepLayout,
    partial_layout: &SpaceOptPartialScratchLayout,
    capacity: u64,
    wg_x: u32,
    membership: Option<&SpaceOptDenseMembership>,
) -> Result<Stage, SpaceOptDenseError> {
    let workgroups = partial_layout.workgroups;
    let chunk = capacity.div_ceil(u64::from(workgroups));
    let acc_scalar = prep_layout.acc_scalar;
    let track_overflow = partial_layout.overflow_name.is_some();

    let mut k = KernelBuilder::new(&format!("{program_name}.partials"));
    if let Some(m) = membership {
        bind_membership_captures(&mut k, &m.captures);
    }

    let lane_valid = k.var(ScalarType::U32, lit_u32(0));
    let lane_score = k.var(acc_scalar, lit_int(acc_scalar, 0));
    let lane_ord = k.var(ScalarType::U64, lit_u64(0));
    let lane_overflow = track_overflow.then(|| k.var(ScalarType::U32, lit_u32(0)));

    let gx = k.bind(convert(group_x(), ScalarType::U64));
    let start = k.bind(mul(gx.clone(), lit_u64(chunk)));
    let raw_end = k.bind(add(start.clone(), lit_u64(chunk)));
    let cap_lit = lit_u64(capacity);
    let end = k.bind(select(
        lt(raw_end.clone(), cap_lit.clone()),
        raw_end,
        cap_lit,
    ));
    let ord_init = k.bind(add(start, convert(thread_x(), ScalarType::U64)));

    let mut loop_err: Option<SpaceOptDenseError> = None;
    k.for_range(ord_init, end, Size::lit(u64::from(wg_x)), |k, ord| {
        let positions = decode_row_major_coords(k, &ord, ordered_extents);
        let emit_candidate = |k: &mut KernelBuilder| {
            let score = gather_factored_score(k, prep_layout, &positions, lane_overflow);
            let cur_v = lane_valid.get();
            let cur_s = lane_score.get();
            let cur_o = lane_ord.get();
            let wins = k.bind(is_better_candidate(
                op, None, &score, &ord, &cur_v, &cur_s, &cur_o,
            ));
            k.if_then(wins, |k| {
                k.assign(lane_valid, lit_u32(1));
                k.assign(lane_score, score);
                k.assign(lane_ord, ord.clone());
            });
        };

        if let Some(m) = membership {
            match eval_membership(k, m, &positions) {
                Ok(is_member) => k.if_then(is_member, emit_candidate),
                Err(err) => loop_err = Some(err),
            }
        } else {
            emit_candidate(k);
        }
    });
    if let Some(err) = loop_err {
        return Err(err);
    }

    emit_workgroup_reduce_and_finish(
        &mut k,
        op,
        acc_scalar,
        wg_x,
        track_overflow,
        lane_valid.get(),
        lane_score.get(),
        lane_ord.get(),
        lane_overflow.map(Local::get),
        |k, best_v, best_s, best_o, best_ovf| {
            k.store(scratch_at(&partial_layout.valid_name, gx.clone()), best_v);
            k.store(scratch_at(&partial_layout.score_name, gx.clone()), best_s);
            k.store(scratch_at(&partial_layout.ordinal_name, gx.clone()), best_o);
            if let (Some(ovf_name), Some(ovf)) = (&partial_layout.overflow_name, best_ovf) {
                k.store(scratch_at(ovf_name, gx), ovf);
            }
        },
    );

    Ok(Stage {
        work: radix_kir::StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(u64::from(workgroups))),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    })
}

fn validate_combine_spec(spec: &SpaceOptDenseCombineSpec<'_>) -> Result<(), SpaceOptDenseError> {
    if spec.combine_wg == 0 || !spec.combine_wg.is_power_of_two() {
        return Err(SpaceOptDenseError::InvalidWorkgroups(
            "combine_wg must be a positive power of two",
        ));
    }
    if spec.ordered_extents.is_empty() {
        return Err(SpaceOptDenseError::InvalidOutputBinding(
            "ordered_extents cannot be empty",
        ));
    }
    if spec.output_name.is_empty() {
        return Err(SpaceOptDenseError::NameCollision(
            "output_name cannot be empty",
        ));
    }
    if spec.fallback.is_none() && spec.result_presence_name.is_none() {
        return Err(SpaceOptDenseError::InvalidOutputBinding(
            "combine stage requires result_presence_name or fallback",
        ));
    }
    let mut names = BTreeSet::new();
    fn check_unique<'a>(
        names: &mut BTreeSet<&'a str>,
        name: &'a str,
    ) -> Result<(), SpaceOptDenseError> {
        if name.is_empty() {
            return Err(SpaceOptDenseError::NameCollision(
                "combine stage buffer or scratch name cannot be empty",
            ));
        }
        if !names.insert(name) {
            return Err(SpaceOptDenseError::NameCollision(
                "combine stage buffer or scratch name collides",
            ));
        }
        Ok(())
    }
    check_unique(&mut names, spec.output_name)?;
    if let Some(presence) = spec.result_presence_name {
        check_unique(&mut names, presence)?;
    }
    check_unique(&mut names, &spec.partial_layout.valid_name)?;
    check_unique(&mut names, &spec.partial_layout.score_name)?;
    check_unique(&mut names, &spec.partial_layout.ordinal_name)?;
    if let Some(ovf) = &spec.partial_layout.overflow_name {
        check_unique(&mut names, ovf)?;
    }
    if let Some((inc_v, inc_s, inc_o)) = spec.incumbent_out {
        check_unique(&mut names, inc_v)?;
        check_unique(&mut names, inc_s)?;
        check_unique(&mut names, inc_o)?;
    }
    if let Some((partial_scored, scored_out)) = spec.scored_count_out {
        check_unique(&mut names, partial_scored)?;
        check_unique(&mut names, scored_out)?;
    }
    match spec.op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            if spec.arg_coords != ArgCoords::Flat {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "scalar Min/Max combine stage requires ArgCoords::Flat",
                ));
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            if spec.fallback.is_some() {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "ArgMin/ArgMax combine stage cannot carry a fallback",
                ));
            }
            if let ArgCoords::RowMajor { rank } = spec.arg_coords
                && usize::from(rank) != spec.ordered_extents.len()
            {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "ArgCoords::RowMajor rank does not match ordered_extents.len()",
                ));
            }
        }
    }
    Ok(())
}

/// Build the reusable Stage 2 (`<name>.combine`) KIR stage reducing `W`
/// partial tuples and writing the final extremum output + optional presence.
///
/// # Errors
///
/// Returns [`SpaceOptDenseError`] if `combine_wg` or output/coordinate settings
/// are invalid.
pub fn build_combine_stage(
    spec: &SpaceOptDenseCombineSpec<'_>,
) -> Result<Stage, SpaceOptDenseError> {
    validate_combine_spec(spec)?;
    let acc_scalar = spec.partial_layout.acc_scalar;
    let workgroups = spec.partial_layout.workgroups;
    let track_overflow = spec.partial_layout.overflow_name.is_some();

    let mut k = KernelBuilder::new(&format!("{}.combine", spec.program_name));
    let out = k.buffer(spec.output_name, spec.output_elem, Access::Write);
    let present = spec
        .result_presence_name
        .map(|name| k.buffer(name, ScalarType::U32, Access::Write));
    let incumbent_out = spec.incumbent_out.map(|(v_name, s_name, o_name)| {
        (
            k.buffer(v_name, ScalarType::U32, Access::Write),
            k.buffer(s_name, acc_scalar, Access::Write),
            k.buffer(o_name, ScalarType::U64, Access::Write),
        )
    });
    let scored_out = spec.scored_count_out.map(|(scratch_name, out_name)| {
        (
            scratch_name,
            k.buffer(out_name, ScalarType::U64, Access::Write),
        )
    });

    let lane_valid = k.var(ScalarType::U32, lit_u32(0));
    let lane_score = k.var(acc_scalar, lit_int(acc_scalar, 0));
    let lane_ord = k.var(ScalarType::U64, lit_u64(0));
    let lane_overflow = track_overflow.then(|| k.var(ScalarType::U32, lit_u32(0)));
    let lane_scored = scored_out
        .as_ref()
        .map(|_| k.var(ScalarType::U64, lit_u64(0)));

    let s_init = k.bind(convert(thread_x(), ScalarType::U64));
    k.for_range(
        s_init,
        lit_u64(u64::from(workgroups)),
        Size::lit(u64::from(spec.combine_wg)),
        |k, s| {
            let pv = k.bind(load(scratch_at(&spec.partial_layout.valid_name, s.clone())));
            let ps = k.bind(load(scratch_at(&spec.partial_layout.score_name, s.clone())));
            let po = k.bind(load(scratch_at(
                &spec.partial_layout.ordinal_name,
                s.clone(),
            )));
            let cur_v = lane_valid.get();
            let cur_s = lane_score.get();
            let cur_o = lane_ord.get();
            let wins = k.bind(is_better_candidate(
                spec.op,
                Some(&pv),
                &ps,
                &po,
                &cur_v,
                &cur_s,
                &cur_o,
            ));
            k.if_then(wins, |k| {
                k.assign(lane_valid, pv);
                k.assign(lane_score, ps);
                k.assign(lane_ord, po);
            });
            if let (Some(ovf_name), Some(ovf_local)) =
                (&spec.partial_layout.overflow_name, lane_overflow)
            {
                let povf = k.bind(load(scratch_at(ovf_name, s.clone())));
                k.assign(ovf_local, bit_or(ovf_local.get(), povf));
            }
            if let (Some((scored_scratch, _)), Some(scored_local)) = (&scored_out, lane_scored) {
                let psc = k.bind(load(scratch_at(scored_scratch, s)));
                k.assign(
                    scored_local,
                    Expr::arith(ArithOp::WrapAdd, scored_local.get(), psc),
                );
            }
        },
    );

    let store_output = |k: &mut KernelBuilder, idx: u32, val: Expr, src_ty: ScalarType| {
        let prepared = if spec.output_policy == StorePolicy::Plain && src_ty != spec.output_elem {
            convert(val, spec.output_elem)
        } else {
            val
        };
        k.store_with(
            out.at(lit_u32(idx)),
            prepared,
            AccessWidth::W1,
            spec.output_policy,
        );
    };

    emit_workgroup_reduce_with_scored(
        &mut k,
        spec.op,
        acc_scalar,
        spec.combine_wg,
        track_overflow,
        lane_valid.get(),
        lane_score.get(),
        lane_ord.get(),
        lane_overflow.map(Local::get),
        lane_scored.map(Local::get),
        |k, best_v, best_s, best_o, best_ovf, best_scored| {
            let emit_result = |k: &mut KernelBuilder| {
                k.if_else(
                    ne(best_v.clone(), lit_u32(0)),
                    |then_k| match spec.op {
                        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
                            store_output(then_k, 0, best_s.clone(), acc_scalar);
                        }
                        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
                            match spec.arg_coords {
                                ArgCoords::Flat => {
                                    store_output(then_k, 0, best_o.clone(), ScalarType::U64);
                                }
                                ArgCoords::RowMajor { .. } => {
                                    let coords = decode_row_major_coords(
                                        then_k,
                                        &best_o,
                                        spec.ordered_extents,
                                    );
                                    for (axis, coord) in coords.into_iter().enumerate() {
                                        let axis_u32 = u32::try_from(axis).unwrap_or(u32::MAX);
                                        store_output(then_k, axis_u32, coord, ScalarType::U64);
                                    }
                                }
                            }
                        }
                    },
                    |else_k| {
                        if let Some(fb) = spec.fallback {
                            else_k.store_with(
                                out.at(lit_u32(0)),
                                lit_int(spec.output_elem, i128::from(fb)),
                                AccessWidth::W1,
                                spec.output_policy,
                            );
                        }
                    },
                );
                // Commit sidecars only after the (possibly trapping) output store succeeds.
                if let Some(present_buf) = &present {
                    k.store(present_buf.at(lit_u32(0)), best_v.clone());
                }
                if let Some((inc_v, inc_s, inc_o)) = &incumbent_out {
                    k.store(inc_v.at(lit_u32(0)), best_v.clone());
                    k.store(inc_s.at(lit_u32(0)), best_s.clone());
                    k.store(inc_o.at(lit_u32(0)), best_o.clone());
                }
                if let (Some((_, scored_buf)), Some(total_scored)) = (&scored_out, best_scored) {
                    k.store(scored_buf.at(lit_u32(0)), total_scored);
                }
            };

            if let Some(ovf) = best_ovf {
                let narrow_ovf = if matches!(
                    spec.op,
                    MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max
                ) && acc_scalar == ScalarType::I64
                    && spec.output_elem == ScalarType::I32
                    && spec.output_policy == StorePolicy::Plain
                {
                    let out_of_i32 = or(
                        lt(
                            best_s.clone(),
                            lit_int(ScalarType::I64, i128::from(i32::MIN)),
                        ),
                        gt(
                            best_s.clone(),
                            lit_int(ScalarType::I64, i128::from(i32::MAX)),
                        ),
                    );
                    let flag = and(ne(best_v.clone(), lit_u32(0)), out_of_i32);
                    select(flag, lit_u32(1), lit_u32(0))
                } else {
                    lit_u32(0)
                };
                let any_ovf = k.bind(bit_or(ovf, narrow_ovf));
                k.if_else(
                    ne(any_ovf, lit_u32(0)),
                    |fault_k| fault_k.fault(FAULT_FATAL_ARITHMETIC, None),
                    emit_result,
                );
            } else {
                emit_result(k);
            }
        },
    );

    Ok(Stage {
        work: radix_kir::StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(spec.combine_wg)), Size::lit(1)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    })
}
