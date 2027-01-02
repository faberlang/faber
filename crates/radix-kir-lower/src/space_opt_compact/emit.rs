//! Integer-only KIR stage emission for bounded survivor compaction:
//! `local_scan`, `group_offsets`, and `scatter`.

use super::{SpaceOptCompactConfig, SpaceOptCompactLayout};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{
    add, convert, convert_with, eq, ge, group_x, gt, lit_int, lit_u32, load, lt, ne, scratch_at,
    select, sub, thread_x,
};
use radix_kir::capability::Feature;
use radix_kir::ir::{ArithOp, FAULT_FATAL_ARITHMETIC, Rounding, StorePolicy};
use radix_kir::{
    Access, Expr, Launch, ScalarType, Size, SpanReason, Stage, StageSpan, StageWork, Target,
};

fn lit_scalar(scalar: ScalarType, value: u64) -> Expr {
    lit_int(scalar, i128::from(value))
}

fn wrap_to(expr: Expr, ty: ScalarType) -> Expr {
    match ty {
        ScalarType::U64 => expr,
        _ => convert_with(expr, ty, StorePolicy::Wrapping, Rounding::NearestEven),
    }
}

fn wrap_add_scalar(a: Expr, b: Expr, ty: ScalarType) -> Expr {
    wrap_to(Expr::arith(ArithOp::WrapAdd, a, b), ty)
}

fn wrap_sub_scalar(a: Expr, b: Expr, ty: ScalarType) -> Expr {
    wrap_to(Expr::arith(ArithOp::WrapSub, a, b), ty)
}

fn wrap_mul_scalar(a: Expr, b: Expr, ty: ScalarType) -> Expr {
    wrap_to(Expr::arith(ArithOp::WrapMul, a, b), ty)
}

fn as_count_scalar(k: &mut KernelBuilder, u32_expr: Expr, count_scalar: ScalarType) -> Expr {
    if count_scalar == ScalarType::U32 {
        k.bind(u32_expr)
    } else {
        k.bind(convert(u32_expr, ScalarType::U64))
    }
}

fn emit_flag_load(
    k: &mut KernelBuilder,
    flags: &radix_kir::build::BufferRef,
    idx: &Expr,
    eff_tile_len: &Expr,
    count_scalar: ScalarType,
) -> Expr {
    let flag_var = k.var(count_scalar, lit_scalar(count_scalar, 0));
    k.if_then(lt(idx.clone(), eff_tile_len.clone()), |then_k| {
        let raw = then_k.bind(flags.load(idx.clone()));
        then_k.assign(
            flag_var,
            select(
                ne(raw, lit_u32(0)),
                lit_scalar(count_scalar, 1),
                lit_scalar(count_scalar, 0),
            ),
        );
    });
    k.bind(flag_var.get())
}

pub(super) fn emit_local_scan_stage(
    config: &SpaceOptCompactConfig,
    layout: &SpaceOptCompactLayout,
    target: &Target,
) -> Stage {
    let count_scalar = layout.count_scalar;
    let wg_x = layout.workgroup_x;
    let num_groups = layout.num_groups;

    let mut k = KernelBuilder::new(&format!("{}.local_scan", config.program_name));
    let flags = k.buffer(&config.flags_input_name, ScalarType::U32, Access::Read);
    let tile_len = k.scalar(&config.tile_len_param, count_scalar);

    let max_tile_lit = lit_scalar(count_scalar, layout.max_tile_len);
    let eff_tile_len = k.bind(select(
        lt(tile_len.clone(), max_tile_lit.clone()),
        tile_len,
        max_tile_lit.clone(),
    ));
    let gx_c = as_count_scalar(&mut k, group_x(), count_scalar);

    if wg_x > 1 && target.supports(Feature::WorkgroupBarrier) {
        let sh_scan = k.shared("sh_scan", count_scalar, Size::lit(u64::from(wg_x)));
        let tx_u32 = k.bind(thread_x());
        let tx_c = as_count_scalar(&mut k, tx_u32.clone(), count_scalar);
        let base = k.bind(wrap_mul_scalar(
            gx_c.clone(),
            lit_scalar(count_scalar, u64::from(wg_x)),
            count_scalar,
        ));
        let idx = k.bind(wrap_add_scalar(base, tx_c, count_scalar));
        let flag = emit_flag_load(&mut k, &flags, &idx, &eff_tile_len, count_scalar);

        k.store(sh_scan.at(tx_u32.clone()), flag.clone());
        k.barrier();

        for step in 0..wg_x.trailing_zeros() {
            let stride = 1u32 << step;
            let next_val = k.var(count_scalar, sh_scan.load(tx_u32.clone()));
            k.if_then(ge(tx_u32.clone(), lit_u32(stride)), |then_k| {
                let cur = then_k.bind(sh_scan.load(tx_u32.clone()));
                let prev_idx = wrap_sub_scalar(tx_u32.clone(), lit_u32(stride), ScalarType::U32);
                let prev = then_k.bind(sh_scan.load(prev_idx));
                then_k.assign(next_val, wrap_add_scalar(cur, prev, count_scalar));
            });
            k.barrier();
            k.store(sh_scan.at(tx_u32.clone()), next_val.get());
            k.barrier();
        }

        let incl = k.bind(sh_scan.load(tx_u32.clone()));
        let local_excl = k.bind(wrap_sub_scalar(incl, flag, count_scalar));
        k.if_then(lt(idx.clone(), max_tile_lit), |then_k| {
            then_k.store(
                scratch_at(&config.local_offsets_scratch_name, idx),
                local_excl,
            );
        });
        k.if_then(eq(tx_u32, lit_u32(0)), |then_k| {
            let group_total = then_k.bind(sh_scan.load(lit_u32(wg_x - 1)));
            then_k.store(
                scratch_at(&config.group_counts_scratch_name, gx_c),
                group_total,
            );
        });
    } else if wg_x == 1 {
        let idx = gx_c.clone();
        let flag = emit_flag_load(&mut k, &flags, &idx, &eff_tile_len, count_scalar);
        k.if_then(lt(idx.clone(), max_tile_lit), |then_k| {
            then_k.store(
                scratch_at(&config.local_offsets_scratch_name, idx),
                lit_scalar(count_scalar, 0),
            );
        });
        k.store(scratch_at(&config.group_counts_scratch_name, gx_c), flag);
    } else {
        // Barrier-free fallback for targets without Feature::WorkgroupBarrier (e.g. Cranelift).
        let tx_u32 = k.bind(thread_x());
        k.if_then(eq(tx_u32, lit_u32(0)), |lead_k| {
            let running = lead_k.var(count_scalar, lit_scalar(count_scalar, 0));
            let base = lead_k.bind(wrap_mul_scalar(
                gx_c.clone(),
                lit_scalar(count_scalar, u64::from(wg_x)),
                count_scalar,
            ));
            lead_k.for_range(lit_u32(0), lit_u32(wg_x), Size::lit(1), |loop_k, t| {
                let t_c = as_count_scalar(loop_k, t, count_scalar);
                let idx = loop_k.bind(wrap_add_scalar(base.clone(), t_c, count_scalar));
                let flag = emit_flag_load(loop_k, &flags, &idx, &eff_tile_len, count_scalar);
                loop_k.if_then(lt(idx.clone(), max_tile_lit.clone()), |in_k| {
                    in_k.store(
                        scratch_at(&config.local_offsets_scratch_name, idx),
                        running.get(),
                    );
                });
                loop_k.assign(running, wrap_add_scalar(running.get(), flag, count_scalar));
            });
            lead_k.store(
                scratch_at(&config.group_counts_scratch_name, gx_c),
                running.get(),
            );
        });
    }

    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(num_groups)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}

pub(super) fn emit_group_offsets_stage(
    config: &SpaceOptCompactConfig,
    layout: &SpaceOptCompactLayout,
) -> Stage {
    let count_scalar = layout.count_scalar;
    let num_groups = layout.num_groups as u32;

    let mut k = KernelBuilder::new(&format!("{}.group_offsets", config.program_name));
    let active_count = k.buffer(
        &config.active_count_output_name,
        count_scalar,
        Access::Write,
    );

    let running = k.var(count_scalar, lit_scalar(count_scalar, 0));
    k.for_range(
        lit_u32(0),
        lit_u32(num_groups),
        Size::lit(1),
        |loop_k, g| {
            let g_c = as_count_scalar(loop_k, g, count_scalar);
            let cnt = loop_k.bind(load(scratch_at(
                &config.group_counts_scratch_name,
                g_c.clone(),
            )));
            loop_k.store(
                scratch_at(&config.group_offsets_scratch_name, g_c),
                running.get(),
            );
            loop_k.assign(running, wrap_add_scalar(running.get(), cnt, count_scalar));
        },
    );
    k.store(active_count.at(lit_scalar(count_scalar, 0)), running.get());

    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}

pub(super) fn emit_scatter_stage(
    config: &SpaceOptCompactConfig,
    layout: &SpaceOptCompactLayout,
) -> Stage {
    let count_scalar = layout.count_scalar;
    let id_scalar = layout.id_scalar;
    let wg_x = layout.workgroup_x;
    let num_groups = layout.num_groups;

    let mut k = KernelBuilder::new(&format!("{}.scatter", config.program_name));
    let flags = k.buffer(&config.flags_input_name, ScalarType::U32, Access::Read);
    let survivor_ids = k.buffer(&config.survivor_ids_output_name, id_scalar, Access::Write);
    let tile_len = k.scalar(&config.tile_len_param, count_scalar);
    let prefix_offset = k.scalar(&config.prefix_offset_param, id_scalar);

    let max_tile_lit = lit_scalar(count_scalar, layout.max_tile_len);
    let eff_tile_len = k.bind(select(
        lt(tile_len.clone(), max_tile_lit.clone()),
        tile_len,
        max_tile_lit,
    ));

    let tx_c = as_count_scalar(&mut k, thread_x(), count_scalar);
    let gx_c = as_count_scalar(&mut k, group_x(), count_scalar);
    let base = k.bind(wrap_mul_scalar(
        gx_c.clone(),
        lit_scalar(count_scalar, u64::from(wg_x)),
        count_scalar,
    ));
    let idx = k.bind(wrap_add_scalar(base, tx_c, count_scalar));

    let id_max = if id_scalar == ScalarType::U64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };

    k.if_then(lt(idx.clone(), eff_tile_len), |tile_k| {
        let raw_flag = tile_k.bind(flags.load(idx.clone()));
        tile_k.if_then(ne(raw_flag, lit_u32(0)), |active_k| {
            let group_off =
                active_k.bind(load(scratch_at(&config.group_offsets_scratch_name, gx_c)));
            let local_off = active_k.bind(load(scratch_at(
                &config.local_offsets_scratch_name,
                idx.clone(),
            )));
            let slot = active_k.bind(wrap_add_scalar(group_off, local_off, count_scalar));

            let idx_id = if count_scalar == id_scalar {
                idx
            } else if id_scalar == ScalarType::U64 {
                active_k.bind(convert(idx, ScalarType::U64))
            } else {
                active_k.bind(convert_with(
                    idx,
                    ScalarType::U32,
                    StorePolicy::Wrapping,
                    Rounding::NearestEven,
                ))
            };

            let rem_budget =
                active_k.bind(sub(lit_scalar(id_scalar, id_max), prefix_offset.clone()));
            active_k.if_then(gt(idx_id.clone(), rem_budget), |fault_k| {
                fault_k.fault(FAULT_FATAL_ARITHMETIC, None);
            });

            let global_id = active_k.bind(wrap_to(add(prefix_offset, idx_id), id_scalar));
            active_k.store(survivor_ids.at(slot), global_id);
        });
    });

    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(u64::from(wg_x)), Size::lit(num_groups)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}
