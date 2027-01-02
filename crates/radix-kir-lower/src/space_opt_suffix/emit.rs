//! KIR emission for `<name>.suffix_partials` over compacted survivor prefix IDs.

use super::validate::ValidatedSuffixPlan;
use super::{
    DEFAULT_PARTIAL_SCORED_NAME, SpaceOptIncumbentSource, SpaceOptSuffixConfig, SpaceOptSuffixError,
};
use crate::space_opt_dense::{
    SpaceOptPartialScratchLayout, bind_membership_captures, decode_row_major_coords,
    emit_workgroup_reduce_with_scored, eval_membership, gather_factored_score, is_better_candidate,
};
use crate::space_opt_prep::SpaceOptPrepLayout;
use radix_kir::build::expr::{
    add, and, convert, div, eq, ge, group_x, gt, lit_int, lit_u32, lit_u64, lt, mul, ne, or, rem,
    scratch_at, select, thread_x,
};
use radix_kir::build::{BufferRef, KernelBuilder, Local};
use radix_kir::ir::{ArithOp, Expr};
use radix_kir::{Access, Launch, ScalarType, Size, SpanReason, Stage, StageSpan, StageWork};
use radix_mir::MirDeviceSpaceFactorPlan;

enum IncumbentHandle {
    None,
    Scalars {
        valid: Expr,
        score: Expr,
        ordinal: Expr,
    },
    Buffers {
        valid: BufferRef,
        score: BufferRef,
        ordinal: BufferRef,
    },
}

fn as_u64(k: &mut KernelBuilder, expr: Expr, scalar: ScalarType) -> Expr {
    if scalar == ScalarType::U64 {
        expr
    } else {
        k.bind(convert(expr, ScalarType::U64))
    }
}

pub(super) fn emit_suffix_partials_stage(
    config: &SpaceOptSuffixConfig,
    plan: &MirDeviceSpaceFactorPlan,
    prep_layout: &SpaceOptPrepLayout,
    partial_layout: &SpaceOptPartialScratchLayout,
    validated: &ValidatedSuffixPlan,
) -> Result<Stage, SpaceOptSuffixError> {
    let workgroups = validated.workgroups;
    let wg_x = validated.workgroup_x;
    let acc_scalar = prep_layout.acc_scalar;
    let suffix_size = validated.suffix_size;
    let prefix_count = validated.prefix_count;
    let domain_capacity = validated.domain_capacity;
    let track_scored = config.scored_count_output_name.is_some();

    let mut k = KernelBuilder::new(&format!(
        "{}.suffix_partials",
        config.prep_config.program_name
    ));
    let survivor_ids = k.buffer(
        &config.survivor_ids_input_name,
        config.id_scalar,
        Access::Read,
    );
    let active_count = k.buffer(
        &config.active_count_input_name,
        config.count_scalar,
        Access::Read,
    );
    if let Some(m) = &config.membership {
        bind_membership_captures(&mut k, &m.captures);
    }

    let incumbent_handle = match &config.incumbent {
        SpaceOptIncumbentSource::None => IncumbentHandle::None,
        SpaceOptIncumbentSource::ScalarParams {
            valid_param,
            score_param,
            ordinal_param,
        } => IncumbentHandle::Scalars {
            valid: k.scalar(valid_param, ScalarType::U32),
            score: k.scalar(score_param, acc_scalar),
            ordinal: k.scalar(ordinal_param, ScalarType::U64),
        },
        SpaceOptIncumbentSource::Buffers {
            valid_buf,
            score_buf,
            ordinal_buf,
        } => IncumbentHandle::Buffers {
            valid: k.buffer(valid_buf, ScalarType::U32, Access::Read),
            score: k.buffer(score_buf, acc_scalar, Access::Read),
            ordinal: k.buffer(ordinal_buf, ScalarType::U64, Access::Read),
        },
    };

    // Step A: Read active_count[0] first before touching survivor_ids, clamping to max_tile_len
    // and flagging any contract breach into sticky lane_overflow.
    let raw_active_typed = k.bind(active_count.load(lit_int(config.count_scalar, 0)));
    let raw_active = as_u64(&mut k, raw_active_typed, config.count_scalar);
    let active_oob = k.bind(gt(raw_active.clone(), lit_u64(config.max_tile_len)));
    let active = k.bind(select(
        active_oob.clone(),
        lit_u64(config.max_tile_len),
        raw_active,
    ));

    let lane_valid = k.var(ScalarType::U32, lit_u32(0));
    let lane_score = k.var(acc_scalar, lit_int(acc_scalar, 0));
    let lane_ord = k.var(ScalarType::U64, lit_u64(0));
    let lane_overflow = k.var(ScalarType::U32, select(active_oob, lit_u32(1), lit_u32(0)));
    let lane_scored = track_scored.then(|| k.var(ScalarType::U64, lit_u64(0)));

    // Step B: Dynamic work partitioning over active * suffix_size (zero inactive prefix work).
    let total_work = k.bind(Expr::arith(ArithOp::WrapMul, active, lit_u64(suffix_size)));
    let w_u64 = u64::from(workgroups);
    let nonzero_chunk = div(
        Expr::arith(ArithOp::WrapAdd, total_work.clone(), lit_u64(w_u64 - 1)),
        lit_u64(w_u64),
    );
    let chunk = k.bind(select(
        eq(total_work.clone(), lit_u64(0)),
        lit_u64(0),
        nonzero_chunk,
    ));

    let gx = k.bind(convert(group_x(), ScalarType::U64));
    let tx = k.bind(convert(thread_x(), ScalarType::U64));
    let group_start = k.bind(Expr::arith(ArithOp::WrapMul, gx.clone(), chunk.clone()));
    let raw_limit = k.bind(Expr::arith(ArithOp::WrapAdd, group_start.clone(), chunk));
    let group_limit = k.bind(select(
        lt(raw_limit.clone(), total_work.clone()),
        raw_limit,
        total_work,
    ));

    // Step C: Merge optional feasible incumbent on gx == 0 && tx == 0 before the loop.
    match incumbent_handle {
        IncumbentHandle::None => {}
        IncumbentHandle::Scalars {
            valid,
            score,
            ordinal,
        } => {
            let is_lead = k.bind(and(eq(gx.clone(), lit_u64(0)), eq(tx.clone(), lit_u64(0))));
            k.if_then(is_lead, |lead_k| {
                emit_incumbent_merge(
                    lead_k,
                    valid,
                    score,
                    ordinal,
                    domain_capacity,
                    lane_valid,
                    lane_score,
                    lane_ord,
                    lane_overflow,
                );
            });
        }
        IncumbentHandle::Buffers {
            valid,
            score,
            ordinal,
        } => {
            let is_lead = k.bind(and(eq(gx.clone(), lit_u64(0)), eq(tx.clone(), lit_u64(0))));
            k.if_then(is_lead, |lead_k| {
                let inc_v = lead_k.bind(valid.load(lit_u32(0)));
                let inc_s = lead_k.bind(score.load(lit_u32(0)));
                let inc_o = lead_k.bind(ordinal.load(lit_u32(0)));
                emit_incumbent_merge(
                    lead_k,
                    inc_v,
                    inc_s,
                    inc_o,
                    domain_capacity,
                    lane_valid,
                    lane_score,
                    lane_ord,
                    lane_overflow,
                );
            });
        }
    }

    // Step D: Visit each surviving prefix's legal suffixes once, preserving source ordinals.
    let mut loop_err: Option<SpaceOptSuffixError> = None;
    k.if_then(lt(group_start.clone(), group_limit.clone()), |active_k| {
        let work_init = active_k.bind(Expr::arith(ArithOp::WrapAdd, group_start, tx));
        active_k.for_range(
            work_init,
            group_limit,
            Size::lit(u64::from(wg_x)),
            |k, work_idx| {
                let suffix_lit = lit_u64(suffix_size);
                let slot = k.bind(div(work_idx.clone(), suffix_lit.clone()));
                let suffix_idx = k.bind(rem(work_idx, suffix_lit));

                let raw_prefix_id = k.bind(survivor_ids.load(slot));
                let orig_prefix_id = as_u64(k, raw_prefix_id, config.id_scalar);

                k.if_else(
                    or(
                        lt(orig_prefix_id.clone(), lit_u64(0)),
                        ge(orig_prefix_id.clone(), lit_u64(prefix_count)),
                    ),
                    |ovf_k| {
                        ovf_k.assign(lane_overflow, lit_u32(1));
                    },
                    |ok_k| {
                        // Use exact add/mul (not Wrap*) so KIR range Facts preserve [0, domain_capacity - 1]
                        // and propagate axis bounds into factor-table reads (e.g. rank-2 pairs & unit suffixes).
                        let source_ord =
                            ok_k.bind(add(mul(orig_prefix_id, lit_u64(suffix_size)), suffix_idx));
                        let positions =
                            decode_row_major_coords(ok_k, &source_ord, &plan.ordered_extents);
                        let emit_candidate = |cand_k: &mut KernelBuilder| {
                            if let Some(scored_var) = lane_scored {
                                cand_k.assign(
                                    scored_var,
                                    Expr::arith(ArithOp::WrapAdd, scored_var.get(), lit_u64(1)),
                                );
                            }
                            let score_ovf = validated.track_score_overflow.then_some(lane_overflow);
                            let score =
                                gather_factored_score(cand_k, prep_layout, &positions, score_ovf);
                            let cur_v = lane_valid.get();
                            let cur_s = lane_score.get();
                            let cur_o = lane_ord.get();
                            let wins = cand_k.bind(is_better_candidate(
                                plan.op,
                                None,
                                &score,
                                &source_ord,
                                &cur_v,
                                &cur_s,
                                &cur_o,
                            ));
                            cand_k.if_then(wins, |win_k| {
                                win_k.assign(lane_valid, lit_u32(1));
                                win_k.assign(lane_score, score);
                                win_k.assign(lane_ord, source_ord.clone());
                            });
                        };

                        if let Some(m) = &config.membership {
                            match eval_membership(ok_k, m, &positions) {
                                Ok(is_member) => ok_k.if_then(is_member, emit_candidate),
                                Err(err) => loop_err = Some(err.into()),
                            }
                        } else {
                            emit_candidate(ok_k);
                        }
                    },
                );
            },
        );
    });
    if let Some(err) = loop_err {
        return Err(err);
    }

    // Step E: Uniform workgroup reduction into W-length partial scratch buffers.
    emit_workgroup_reduce_with_scored(
        &mut k,
        plan.op,
        acc_scalar,
        wg_x,
        true,
        lane_valid.get(),
        lane_score.get(),
        lane_ord.get(),
        Some(lane_overflow.get()),
        lane_scored.map(Local::get),
        |k, best_v, best_s, best_o, best_ovf, best_scored| {
            k.store(scratch_at(&partial_layout.valid_name, gx.clone()), best_v);
            k.store(scratch_at(&partial_layout.score_name, gx.clone()), best_s);
            k.store(scratch_at(&partial_layout.ordinal_name, gx.clone()), best_o);
            if let (Some(ovf_name), Some(ovf)) = (&partial_layout.overflow_name, best_ovf) {
                k.store(scratch_at(ovf_name, gx.clone()), ovf);
            }
            if track_scored && let Some(scored_val) = best_scored {
                k.store(scratch_at(DEFAULT_PARTIAL_SCORED_NAME, gx), scored_val);
            }
        },
    );

    Ok(Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(u64::from(workgroups))),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_incumbent_merge(
    lead_k: &mut KernelBuilder,
    inc_v: Expr,
    inc_s: Expr,
    inc_o: Expr,
    domain_capacity: u64,
    lane_valid: Local,
    lane_score: Local,
    lane_ord: Local,
    lane_overflow: Local,
) {
    lead_k.if_then(ne(inc_v, lit_u32(0)), |valid_k| {
        valid_k.if_else(
            ge(inc_o.clone(), lit_u64(domain_capacity)),
            |ovf_k| {
                ovf_k.assign(lane_overflow, lit_u32(1));
            },
            |ok_k| {
                ok_k.assign(lane_valid, lit_u32(1));
                ok_k.assign(lane_score, inc_s);
                ok_k.assign(lane_ord, inc_o);
            },
        );
    });
}
