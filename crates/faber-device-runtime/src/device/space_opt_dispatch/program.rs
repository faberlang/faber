//! Composed KIR program builders for staged device space-optimization dispatch.

use super::plan::{SpaceOptBoundedTilePlan, SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute};
use super::rewrite::{attach_identity_extents, internalize_stage, validate_kir_program};
use super::{SpaceOptDispatchError, SpaceOptDispatchSpec};
use radix_kir::build::expr::{convert, lit_int, lit_u32, lit_u64, load};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, Constant, Expr, StorePolicy};
use radix_kir::{
    Access, Launch, Program, ScalarType, Scratch, ScratchInit, Size, SpanReason, Stage, StageSpan,
    StageWork, Target, Type,
};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_bounds::{
    SpaceOptBoundsLayout, SpaceOptPrefixBoundsConfig, build_row_extrema_and_prefix_bounds_stages,
};
use radix_kir_lower::space_opt_compact::{
    SpaceOptCompactConfig, SpaceOptCompactLayout, build_survivor_compaction_stages,
};
use radix_kir_lower::space_opt_dense::{
    SpaceOptDenseConfig, SpaceOptDenseSummary, build_dense_space_fold,
};
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepLayout, build_factor_prep_stage,
};
use radix_kir_lower::space_opt_suffix::{
    SpaceOptIncumbentBuffers, SpaceOptIncumbentSource, SpaceOptSuffixConfig, SpaceOptSuffixLayout,
    build_suffix_fold_stages,
};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum bounded tiles admitted into a single self-contained KIR `Program`
/// (used by `kir_grid_units` for single-command-buffer GPU and CPU dispatch).
pub const MAX_SINGLE_PROGRAM_TILES: u64 = 16;

const SCRATCH_FLAGS: &str = "survivor_flags";
const SCRATCH_IDS: &str = "survivor_ids";
const SCRATCH_ACTIVE: &str = "active_count";
pub(crate) const SCRATCH_TMP_OUT: &str = "tile_tmp_out";
pub(crate) const SCRATCH_TMP_PRESENT: &str = "tile_tmp_present";
const INC_A_VALID: &str = "inc_a_valid";
const INC_A_SCORE: &str = "inc_a_score";
const INC_A_ORDINAL: &str = "inc_a_ordinal";
const INC_B_VALID: &str = "inc_b_valid";
const INC_B_SCORE: &str = "inc_b_score";
const INC_B_ORDINAL: &str = "inc_b_ordinal";
const INC_IN_VALID: &str = "inc_in_valid";
const INC_IN_SCORE: &str = "inc_in_score";
const INC_IN_ORDINAL: &str = "inc_in_ordinal";
const INC_OUT_VALID: &str = "inc_out_valid";
const INC_OUT_SCORE: &str = "inc_out_score";
const INC_OUT_ORDINAL: &str = "inc_out_ordinal";
pub(crate) const BUF_TILE_SCORED: &str = "tile_scored_count";
pub(crate) const BUF_TOTAL_ACTIVE: &str = "total_active_count";
pub(crate) const BUF_TOTAL_SCORED: &str = "total_scored_count";

/// Constant-size compiled program bundle supporting arbitrarily many tiles.
#[derive(Debug, Clone)]
pub enum SpaceOptStagedBundle {
    BoundedTiled {
        plan: SpaceOptBoundedTilePlan,
        spec: SpaceOptDispatchSpec,
        prep_layout: SpaceOptPrepLayout,
        bounds_layout: SpaceOptBoundsLayout,
        compact_layout: SpaceOptCompactLayout,
        suffix_layout: SpaceOptSuffixLayout,
        prep_program: Program,
        seed_tile_program: Program,
        bounded_tile_program: Option<Program>,
        final_tile_program: Option<Program>,
        enable_work_counters: bool,
    },
    DenseFactored {
        spec: SpaceOptDispatchSpec,
        summary: SpaceOptDenseSummary,
        program: Program,
        budget_bytes: u64,
    },
    OrdinaryDevice {
        reason: String,
        target_id: String,
        budget_bytes: u64,
    },
}

fn declare_scratch(builder: &mut ProgramBuilder, scratch: &Scratch) {
    builder.scratch(
        &scratch.name,
        scratch.elem.clone(),
        scratch.len.clone(),
        scratch.init,
    );
}

fn build_prep_config(
    spec: &SpaceOptDispatchSpec,
    workgroup_x_override: Option<u32>,
) -> SpaceOptPrepConfig {
    let plan = spec.prep_source.plan();
    let mut cfg = SpaceOptPrepConfig::new(&spec.program_name, plan.scratch.max_scratch_bytes);
    cfg.tier = spec.tier;
    cfg.determinism = spec.determinism;
    cfg.workgroup_x_override = workgroup_x_override;
    cfg
}

fn build_bounds_config(
    spec: &SpaceOptDispatchSpec,
    prep_cfg: SpaceOptPrepConfig,
    split_depth: usize,
    tile_len: u64,
    workgroup_x_override: Option<u32>,
    inc_bufs: Option<(String, String)>,
) -> SpaceOptPrefixBoundsConfig {
    let mut cfg = SpaceOptPrefixBoundsConfig::new(
        spec.prep_source.clone(),
        prep_cfg,
        split_depth,
        tile_len,
        u64::MAX,
    );
    cfg.incumbent_buffers = inc_bufs;
    cfg.allow_masked_dense_table_reads = spec.allow_masked_dense_table_reads;
    cfg.workgroup_x_override = workgroup_x_override;
    cfg
}

fn build_compact_config(
    spec: &SpaceOptDispatchSpec,
    max_tile_len: u64,
    workgroup_x_override: Option<u32>,
) -> SpaceOptCompactConfig {
    let mut cfg = SpaceOptCompactConfig::new(&spec.program_name, max_tile_len, u64::MAX);
    cfg.workgroup_x_override = workgroup_x_override;
    cfg.tier = spec.tier;
    cfg.determinism = spec.determinism;
    cfg
}

#[allow(clippy::too_many_arguments)]
fn build_suffix_config(
    spec: &SpaceOptDispatchSpec,
    prep_cfg: SpaceOptPrepConfig,
    split_depth: usize,
    max_tile_len: u64,
    max_workgroups: u32,
    workgroup_x_override: Option<u32>,
    incumbent: SpaceOptIncumbentSource,
    incumbent_out: Option<SpaceOptIncumbentBuffers>,
    scored_count_output_name: Option<String>,
) -> SpaceOptSuffixConfig {
    let mut cfg = SpaceOptSuffixConfig::new(
        spec.prep_source.clone(),
        prep_cfg,
        split_depth,
        max_tile_len,
        &spec.output_name,
        spec.output_elem,
        u64::MAX,
    );
    cfg.output_policy = spec.output_policy;
    cfg.arg_coords = spec.arg_coords;
    cfg.result_presence_name = spec.result_presence_name.clone();
    cfg.fallback = spec.fallback;
    cfg.membership = spec.membership.clone();
    cfg.incumbent = incumbent;
    cfg.incumbent_out = incumbent_out;
    cfg.scored_count_output_name = scored_count_output_name;
    cfg.workgroup_x_override = workgroup_x_override;
    cfg.max_workgroups = max_workgroups;
    cfg
}

/// Build ONE self-contained multi-stage `Program` for `BoundedTiled` when
/// `num_bounded_tiles <= MAX_SINGLE_PROGRAM_TILES` (used by `kir_grid_units` for
/// both Cranelift CPU KIR and single-command-buffer GPU dispatch).
///
/// # Errors
///
/// Returns [`SpaceOptDispatchError`] if `num_bounded_tiles` exceeds
/// [`MAX_SINGLE_PROGRAM_TILES`] or KIR validation/legalization fails.
pub fn build_bounded_single_program(
    spec: &SpaceOptDispatchSpec,
    tile_plan: &SpaceOptBoundedTilePlan,
    target: &Target,
    budget: &SpaceOptDeviceBudgetConfig,
) -> Result<Program, SpaceOptDispatchError> {
    if tile_plan.peak_scratch_bytes > budget.max_scratch_bytes {
        return Err(SpaceOptDispatchError::InvalidPlan(
            "bounded tile plan peak scratch exceeds budget",
        ));
    }
    if tile_plan.num_bounded_tiles > MAX_SINGLE_PROGRAM_TILES {
        return Err(SpaceOptDispatchError::TooManyTilesForSingleProgram {
            num_bounded_tiles: tile_plan.num_bounded_tiles,
            limit: MAX_SINGLE_PROGRAM_TILES,
        });
    }

    let prep_cfg = build_prep_config(spec, budget.workgroup_x_override);
    let (prep_scratch, prep_stage, prep_layout) =
        build_factor_prep_stage(&spec.prep_source, &prep_cfg, target)?;

    let max_tile_len = tile_plan.tile_len.max(tile_plan.seed_tile_len);
    let compact_cfg = build_compact_config(spec, max_tile_len, budget.workgroup_x_override);
    let compact_stages = build_survivor_compaction_stages(&compact_cfg, target)?;

    let seed_bounds_cfg = build_bounds_config(
        spec,
        prep_cfg.clone(),
        tile_plan.split_depth,
        tile_plan.seed_tile_len,
        budget.workgroup_x_override,
        None,
    );
    let (row_extrema_scratch, row_extrema_stage, seed_bounds_stage, bounds_layout) =
        build_row_extrema_and_prefix_bounds_stages(&seed_bounds_cfg, &prep_layout, target)?;

    let out_cells = match spec.arg_coords {
        ArgCoords::Flat => 1u64,
        ArgCoords::RowMajor { rank } => u64::from(rank),
    };
    let mut suffix_cfg = build_suffix_config(
        spec,
        prep_cfg.clone(),
        tile_plan.split_depth,
        max_tile_len,
        tile_plan.workgroups,
        budget.workgroup_x_override,
        SpaceOptIncumbentSource::None,
        None,
        None,
    );
    if tile_plan.num_bounded_tiles > 0 {
        suffix_cfg.output_name = SCRATCH_TMP_OUT.to_owned();
        suffix_cfg.output_policy = StorePolicy::Wrapping;
        suffix_cfg.result_presence_name = spec
            .result_presence_name
            .as_ref()
            .map(|_| SCRATCH_TMP_PRESENT.to_owned());
        suffix_cfg.incumbent_out = Some(SpaceOptIncumbentBuffers {
            valid_buf: INC_A_VALID.to_owned(),
            score_buf: INC_A_SCORE.to_owned(),
            ordinal_buf: INC_A_ORDINAL.to_owned(),
        });
    }
    let seed_suffix = build_suffix_fold_stages(&suffix_cfg, &prep_layout, target)?;

    let mut builder = ProgramBuilder::new(&spec.program_name, target, spec.tier);
    builder.determinism(spec.determinism);
    declare_scratch(&mut builder, &prep_scratch);
    if let Some(re_scratch) = &row_extrema_scratch {
        declare_scratch(&mut builder, re_scratch);
    }
    builder.scratch(
        SCRATCH_FLAGS,
        Type::Scalar(ScalarType::U32),
        Size::lit(max_tile_len),
        ScratchInit::Undefined,
    );
    declare_scratch(&mut builder, &compact_stages.local_offsets_scratch);
    declare_scratch(&mut builder, &compact_stages.group_counts_scratch);
    declare_scratch(&mut builder, &compact_stages.group_offsets_scratch);
    builder.scratch(
        SCRATCH_IDS,
        Type::Scalar(compact_stages.layout.id_scalar),
        Size::lit(max_tile_len),
        ScratchInit::Undefined,
    );
    builder.scratch(
        SCRATCH_ACTIVE,
        Type::Scalar(compact_stages.layout.count_scalar),
        Size::lit(1),
        ScratchInit::Undefined,
    );
    seed_suffix.declare_scratches_on(&mut builder);

    let mut scratch_names: BTreeSet<&str> = [
        SCRATCH_FLAGS,
        SCRATCH_IDS,
        SCRATCH_ACTIVE,
        SCRATCH_TMP_OUT,
        SCRATCH_TMP_PRESENT,
        INC_A_VALID,
        INC_A_SCORE,
        INC_A_ORDINAL,
        INC_B_VALID,
        INC_B_SCORE,
        INC_B_ORDINAL,
    ]
    .into_iter()
    .collect();

    if tile_plan.num_bounded_tiles > 0 {
        builder.scratch(
            SCRATCH_TMP_OUT,
            Type::Scalar(spec.output_elem),
            Size::lit(out_cells),
            ScratchInit::Undefined,
        );
        if spec.result_presence_name.is_some() {
            builder.scratch(
                SCRATCH_TMP_PRESENT,
                Type::Scalar(ScalarType::U32),
                Size::lit(1),
                ScratchInit::Undefined,
            );
        } else {
            scratch_names.remove(SCRATCH_TMP_PRESENT);
        }
        for (v_name, s_name, o_name) in [
            (INC_A_VALID, INC_A_SCORE, INC_A_ORDINAL),
            (INC_B_VALID, INC_B_SCORE, INC_B_ORDINAL),
        ] {
            builder.scratch(
                v_name,
                Type::Scalar(ScalarType::U32),
                Size::lit(1),
                ScratchInit::Undefined,
            );
            builder.scratch(
                s_name,
                Type::Scalar(prep_layout.acc_scalar),
                Size::lit(1),
                ScratchInit::Undefined,
            );
            builder.scratch(
                o_name,
                Type::Scalar(ScalarType::U64),
                Size::lit(1),
                ScratchInit::Undefined,
            );
        }
    } else {
        scratch_names.remove(SCRATCH_TMP_OUT);
        scratch_names.remove(SCRATCH_TMP_PRESENT);
    }

    let mut program = builder.build();
    program.stages.push(prep_stage);
    if let Some(re_stage) = row_extrema_stage {
        program.stages.push(re_stage);
    }

    let seed_scalars = BTreeMap::from([
        (
            seed_bounds_cfg.prefix_offset_param.as_str(),
            Constant::Int {
                ty: bounds_layout.index_scalar,
                value: 0,
            },
        ),
        (
            seed_bounds_cfg.incumbent_valid_param.as_str(),
            Constant::Int {
                ty: ScalarType::U32,
                value: 0,
            },
        ),
        (
            seed_bounds_cfg.incumbent_score_param.as_str(),
            Constant::Int {
                ty: prep_layout.acc_scalar,
                value: 0,
            },
        ),
        (
            compact_cfg.tile_len_param.as_str(),
            Constant::Int {
                ty: compact_stages.layout.count_scalar,
                value: i128::from(tile_plan.seed_tile_len),
            },
        ),
    ]);

    let push_tile = |prog: &mut Program,
                     tag: u64,
                     bounds_s: Stage,
                     suffix_s: radix_kir_lower::space_opt_suffix::SpaceOptSuffixStages,
                     scalars: &BTreeMap<&str, Constant>| {
        prog.stages.push(internalize_stage(
            bounds_s,
            format!("{}.t{tag}.prefix_bounds", spec.program_name),
            &scratch_names,
            scalars,
        ));
        prog.stages.push(internalize_stage(
            compact_stages.local_scan_stage.clone(),
            format!("{}.t{tag}.local_scan", spec.program_name),
            &scratch_names,
            scalars,
        ));
        prog.stages.push(internalize_stage(
            compact_stages.group_offsets_stage.clone(),
            format!("{}.t{tag}.group_offsets", spec.program_name),
            &scratch_names,
            scalars,
        ));
        prog.stages.push(internalize_stage(
            compact_stages.scatter_stage.clone(),
            format!("{}.t{tag}.scatter", spec.program_name),
            &scratch_names,
            scalars,
        ));
        prog.stages.push(internalize_stage(
            suffix_s.suffix_partials_stage,
            format!("{}.t{tag}.suffix_partials", spec.program_name),
            &scratch_names,
            scalars,
        ));
        prog.stages.push(internalize_stage(
            suffix_s.combine_stage,
            format!("{}.t{tag}.combine", spec.program_name),
            &scratch_names,
            scalars,
        ));
    };

    push_tile(
        &mut program,
        0,
        seed_bounds_stage,
        seed_suffix,
        &seed_scalars,
    );

    for t in 0..tile_plan.num_bounded_tiles {
        let offset = tile_plan.seed_tile_len + t * tile_plan.tile_len;
        let actual_len = tile_plan.tile_len.min(tile_plan.total_prefixes - offset);
        let (inc_in_v, inc_in_s, inc_in_o, inc_out_v, inc_out_s, inc_out_o) = if t % 2 == 0 {
            (
                INC_A_VALID,
                INC_A_SCORE,
                INC_A_ORDINAL,
                INC_B_VALID,
                INC_B_SCORE,
                INC_B_ORDINAL,
            )
        } else {
            (
                INC_B_VALID,
                INC_B_SCORE,
                INC_B_ORDINAL,
                INC_A_VALID,
                INC_A_SCORE,
                INC_A_ORDINAL,
            )
        };
        let is_final = t + 1 == tile_plan.num_bounded_tiles;

        let bounds_cfg = build_bounds_config(
            spec,
            prep_cfg.clone(),
            tile_plan.split_depth,
            actual_len,
            budget.workgroup_x_override,
            Some((inc_in_v.to_owned(), inc_in_s.to_owned())),
        );
        let (_, _, tile_bounds_stage, tile_bounds_layout) =
            build_row_extrema_and_prefix_bounds_stages(&bounds_cfg, &prep_layout, target)?;

        let mut tile_suffix_cfg = build_suffix_config(
            spec,
            prep_cfg.clone(),
            tile_plan.split_depth,
            max_tile_len,
            tile_plan.workgroups,
            budget.workgroup_x_override,
            SpaceOptIncumbentSource::Buffers {
                valid_buf: inc_in_v.to_owned(),
                score_buf: inc_in_s.to_owned(),
                ordinal_buf: inc_in_o.to_owned(),
            },
            if is_final {
                None
            } else {
                Some(SpaceOptIncumbentBuffers {
                    valid_buf: inc_out_v.to_owned(),
                    score_buf: inc_out_s.to_owned(),
                    ordinal_buf: inc_out_o.to_owned(),
                })
            },
            None,
        );
        if !is_final {
            tile_suffix_cfg.output_name = SCRATCH_TMP_OUT.to_owned();
            tile_suffix_cfg.output_policy = StorePolicy::Wrapping;
            tile_suffix_cfg.result_presence_name = spec
                .result_presence_name
                .as_ref()
                .map(|_| SCRATCH_TMP_PRESENT.to_owned());
        }
        let tile_suffix = build_suffix_fold_stages(&tile_suffix_cfg, &prep_layout, target)?;

        let tile_scalars = BTreeMap::from([
            (
                bounds_cfg.prefix_offset_param.as_str(),
                Constant::Int {
                    ty: tile_bounds_layout.index_scalar,
                    value: i128::from(offset),
                },
            ),
            (
                compact_cfg.tile_len_param.as_str(),
                Constant::Int {
                    ty: compact_stages.layout.count_scalar,
                    value: i128::from(actual_len),
                },
            ),
        ]);

        push_tile(
            &mut program,
            t + 1,
            tile_bounds_stage,
            tile_suffix,
            &tile_scalars,
        );
    }

    attach_identity_extents(&mut program);
    validate_kir_program(&program, target)?;
    Ok(program)
}

fn emit_seed_counters_stage(program_name: &str) -> Stage {
    let mut k = KernelBuilder::new(&format!("{program_name}.seed_counters"));
    let tile_scored = k.buffer(BUF_TILE_SCORED, ScalarType::U64, Access::Read);
    let total_active = k.buffer(BUF_TOTAL_ACTIVE, ScalarType::U64, Access::Write);
    let total_scored = k.buffer(BUF_TOTAL_SCORED, ScalarType::U64, Access::Write);
    let scored = k.bind(load(tile_scored.at(lit_u32(0))));
    k.store(total_active.at(lit_u32(0)), lit_u64(0));
    k.store(total_scored.at(lit_u32(0)), scored);
    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}

fn emit_accum_counters_stage(program_name: &str, count_scalar: ScalarType) -> Stage {
    let mut k = KernelBuilder::new(&format!("{program_name}.accum_counters"));
    let active_in = k.buffer(SCRATCH_ACTIVE, count_scalar, Access::Read);
    let tile_scored = k.buffer(BUF_TILE_SCORED, ScalarType::U64, Access::Read);
    let total_active = k.buffer(BUF_TOTAL_ACTIVE, ScalarType::U64, Access::ReadWrite);
    let total_scored = k.buffer(BUF_TOTAL_SCORED, ScalarType::U64, Access::ReadWrite);

    let active_raw = k.bind(load(active_in.at(lit_int(count_scalar, 0))));
    let active_u64 = if count_scalar == ScalarType::U64 {
        active_raw
    } else {
        k.bind(convert(active_raw, ScalarType::U64))
    };
    let scored_u64 = k.bind(load(tile_scored.at(lit_u32(0))));

    let prev_active = k.bind(load(total_active.at(lit_u32(0))));
    let prev_scored = k.bind(load(total_scored.at(lit_u32(0))));
    k.store(
        total_active.at(lit_u32(0)),
        Expr::arith(ArithOp::WrapAdd, prev_active, active_u64),
    );
    k.store(
        total_scored.at(lit_u32(0)),
        Expr::arith(ArithOp::WrapAdd, prev_scored, scored_u64),
    );
    Stage {
        work: StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_tile_program(
    program_name: &str,
    spec: &SpaceOptDispatchSpec,
    target: &Target,
    prep_scratch: &Scratch,
    row_extrema_scratch: Option<&Scratch>,
    bounds_stage: Stage,
    compact_local_offsets: &Scratch,
    compact_group_counts: &Scratch,
    compact_group_offsets: &Scratch,
    compact_local_scan: Stage,
    compact_group_offsets_stage: Stage,
    compact_scatter: Stage,
    suffix_stages: radix_kir_lower::space_opt_suffix::SpaceOptSuffixStages,
    counter_stage: Option<Stage>,
) -> Result<Program, SpaceOptDispatchError> {
    let mut builder = ProgramBuilder::new(program_name, target, spec.tier);
    builder.determinism(spec.determinism);
    declare_scratch(&mut builder, prep_scratch);
    if let Some(re) = row_extrema_scratch {
        declare_scratch(&mut builder, re);
    }
    declare_scratch(&mut builder, compact_local_offsets);
    declare_scratch(&mut builder, compact_group_counts);
    declare_scratch(&mut builder, compact_group_offsets);
    suffix_stages.declare_scratches_on(&mut builder);

    let mut program = builder.build();
    program.stages.push(bounds_stage);
    program.stages.push(compact_local_scan);
    program.stages.push(compact_group_offsets_stage);
    program.stages.push(compact_scatter);
    program.stages.push(suffix_stages.suffix_partials_stage);
    program.stages.push(suffix_stages.combine_stage);
    if let Some(counter) = counter_stage {
        program.stages.push(counter);
    }
    attach_identity_extents(&mut program);
    validate_kir_program(&program, target)?;
    Ok(program)
}

/// Build a constant-size compiled-ready staged bundle for ANY number of tiles.
///
/// # Errors
///
/// Returns [`SpaceOptDispatchError`] if any stage validation or legalization fails.
pub fn build_staged_bundle(
    spec: &SpaceOptDispatchSpec,
    route: &SpaceOptDeviceRoute,
    budget: &SpaceOptDeviceBudgetConfig,
    target: &Target,
) -> Result<SpaceOptStagedBundle, SpaceOptDispatchError> {
    match route {
        SpaceOptDeviceRoute::OrdinaryDevice {
            reason,
            target_id,
            budget_bytes,
        } => Ok(SpaceOptStagedBundle::OrdinaryDevice {
            reason: reason.clone(),
            target_id: target_id.clone(),
            budget_bytes: *budget_bytes,
        }),
        SpaceOptDeviceRoute::DenseFactored(summary_plan) => {
            if summary_plan.peak_scratch_bytes > budget.max_scratch_bytes {
                return Err(SpaceOptDispatchError::InvalidPlan(
                    "dense plan peak scratch exceeds budget",
                ));
            }
            let prep_cfg = build_prep_config(spec, budget.workgroup_x_override);
            let mut dense_cfg = SpaceOptDenseConfig::new(
                spec.prep_source.clone(),
                prep_cfg,
                &spec.output_name,
                spec.output_elem,
                summary_plan.budget_bytes,
            );
            dense_cfg.output_policy = spec.output_policy;
            dense_cfg.arg_coords = spec.arg_coords;
            dense_cfg.result_presence_name = spec.result_presence_name.clone();
            dense_cfg.fallback = spec.fallback;
            dense_cfg.membership = spec.membership.clone();
            dense_cfg.workgroup_x_override = budget.workgroup_x_override;
            dense_cfg.max_workgroups = budget.max_workgroups;
            let (program, summary) = build_dense_space_fold(&dense_cfg, target)?;
            Ok(SpaceOptStagedBundle::DenseFactored {
                spec: spec.clone(),
                summary,
                program,
                budget_bytes: summary_plan.budget_bytes,
            })
        }
        SpaceOptDeviceRoute::BoundedTiled(tile_plan) => {
            if tile_plan.peak_scratch_bytes > budget.max_scratch_bytes {
                return Err(SpaceOptDispatchError::InvalidPlan(
                    "bounded tile plan peak scratch exceeds budget",
                ));
            }
            if budget.enable_work_counters != (tile_plan.counter_bytes > 0) {
                return Err(SpaceOptDispatchError::InvalidPlan(
                    "bounded tile plan work counter setting mismatches budget",
                ));
            }
            let prep_cfg = build_prep_config(spec, budget.workgroup_x_override);
            let (prep_scratch, prep_stage, prep_layout) =
                build_factor_prep_stage(&spec.prep_source, &prep_cfg, target)?;

            let max_tile_len = tile_plan.tile_len.max(tile_plan.seed_tile_len);
            let compact_cfg = build_compact_config(spec, max_tile_len, budget.workgroup_x_override);
            let compact_stages = build_survivor_compaction_stages(&compact_cfg, target)?;

            let seed_bounds_cfg = build_bounds_config(
                spec,
                prep_cfg.clone(),
                tile_plan.split_depth,
                tile_plan.seed_tile_len,
                budget.workgroup_x_override,
                None,
            );
            let (row_extrema_scratch, row_extrema_stage, seed_bounds_stage, bounds_layout) =
                build_row_extrema_and_prefix_bounds_stages(&seed_bounds_cfg, &prep_layout, target)?;

            let mut prep_builder = ProgramBuilder::new(&spec.program_name, target, spec.tier);
            prep_builder.determinism(spec.determinism);
            declare_scratch(&mut prep_builder, &prep_scratch);
            if let Some(re_scratch) = &row_extrema_scratch {
                declare_scratch(&mut prep_builder, re_scratch);
            }
            let mut prep_program = prep_builder.build();
            prep_program.stages.push(prep_stage);
            if let Some(re_stage) = row_extrema_stage {
                prep_program.stages.push(re_stage);
            }
            attach_identity_extents(&mut prep_program);
            validate_kir_program(&prep_program, target)?;

            let scored_out = budget
                .enable_work_counters
                .then(|| BUF_TILE_SCORED.to_owned());

            let has_bounded_tiles = tile_plan.num_bounded_tiles > 0;
            let mut seed_suffix_cfg = build_suffix_config(
                spec,
                prep_cfg.clone(),
                tile_plan.split_depth,
                max_tile_len,
                tile_plan.workgroups,
                budget.workgroup_x_override,
                SpaceOptIncumbentSource::None,
                has_bounded_tiles.then(|| SpaceOptIncumbentBuffers {
                    valid_buf: INC_OUT_VALID.to_owned(),
                    score_buf: INC_OUT_SCORE.to_owned(),
                    ordinal_buf: INC_OUT_ORDINAL.to_owned(),
                }),
                scored_out.clone(),
            );
            if has_bounded_tiles {
                seed_suffix_cfg.output_name = SCRATCH_TMP_OUT.to_owned();
                seed_suffix_cfg.output_policy = StorePolicy::Wrapping;
                seed_suffix_cfg.result_presence_name = spec
                    .result_presence_name
                    .as_ref()
                    .map(|_| SCRATCH_TMP_PRESENT.to_owned());
            }
            let seed_suffix_stages =
                build_suffix_fold_stages(&seed_suffix_cfg, &prep_layout, target)?;
            let mut suffix_layout = seed_suffix_stages.layout.clone();
            let seed_counter = budget
                .enable_work_counters
                .then(|| emit_seed_counters_stage(&spec.program_name));
            let seed_tile_program = assemble_tile_program(
                &format!("{}_seed", spec.program_name),
                spec,
                target,
                &prep_scratch,
                row_extrema_scratch.as_ref(),
                seed_bounds_stage,
                &compact_stages.local_offsets_scratch,
                &compact_stages.group_counts_scratch,
                &compact_stages.group_offsets_scratch,
                compact_stages.local_scan_stage.clone(),
                compact_stages.group_offsets_stage.clone(),
                compact_stages.scatter_stage.clone(),
                seed_suffix_stages,
                seed_counter,
            )?;

            let (bounded_tile_program, final_tile_program) = if has_bounded_tiles {
                let bounded_bounds_cfg = build_bounds_config(
                    spec,
                    prep_cfg.clone(),
                    tile_plan.split_depth,
                    max_tile_len,
                    budget.workgroup_x_override,
                    Some((INC_IN_VALID.to_owned(), INC_IN_SCORE.to_owned())),
                );
                let (_, _, bounded_bounds_stage, _) = build_row_extrema_and_prefix_bounds_stages(
                    &bounded_bounds_cfg,
                    &prep_layout,
                    target,
                )?;

                let bounded_prog = if tile_plan.num_bounded_tiles >= 2 {
                    let mut bounded_suffix_cfg = build_suffix_config(
                        spec,
                        prep_cfg.clone(),
                        tile_plan.split_depth,
                        max_tile_len,
                        tile_plan.workgroups,
                        budget.workgroup_x_override,
                        SpaceOptIncumbentSource::Buffers {
                            valid_buf: INC_IN_VALID.to_owned(),
                            score_buf: INC_IN_SCORE.to_owned(),
                            ordinal_buf: INC_IN_ORDINAL.to_owned(),
                        },
                        Some(SpaceOptIncumbentBuffers {
                            valid_buf: INC_OUT_VALID.to_owned(),
                            score_buf: INC_OUT_SCORE.to_owned(),
                            ordinal_buf: INC_OUT_ORDINAL.to_owned(),
                        }),
                        scored_out.clone(),
                    );
                    bounded_suffix_cfg.output_name = SCRATCH_TMP_OUT.to_owned();
                    bounded_suffix_cfg.output_policy = StorePolicy::Wrapping;
                    bounded_suffix_cfg.result_presence_name = spec
                        .result_presence_name
                        .as_ref()
                        .map(|_| SCRATCH_TMP_PRESENT.to_owned());
                    let bounded_suffix_stages =
                        build_suffix_fold_stages(&bounded_suffix_cfg, &prep_layout, target)?;
                    let bounded_counter = budget.enable_work_counters.then(|| {
                        emit_accum_counters_stage(
                            &spec.program_name,
                            compact_stages.layout.count_scalar,
                        )
                    });
                    Some(assemble_tile_program(
                        &format!("{}_bounded", spec.program_name),
                        spec,
                        target,
                        &prep_scratch,
                        row_extrema_scratch.as_ref(),
                        bounded_bounds_stage.clone(),
                        &compact_stages.local_offsets_scratch,
                        &compact_stages.group_counts_scratch,
                        &compact_stages.group_offsets_scratch,
                        compact_stages.local_scan_stage.clone(),
                        compact_stages.group_offsets_stage.clone(),
                        compact_stages.scatter_stage.clone(),
                        bounded_suffix_stages,
                        bounded_counter,
                    )?)
                } else {
                    None
                };

                let final_suffix_cfg = build_suffix_config(
                    spec,
                    prep_cfg,
                    tile_plan.split_depth,
                    max_tile_len,
                    tile_plan.workgroups,
                    budget.workgroup_x_override,
                    SpaceOptIncumbentSource::Buffers {
                        valid_buf: INC_IN_VALID.to_owned(),
                        score_buf: INC_IN_SCORE.to_owned(),
                        ordinal_buf: INC_IN_ORDINAL.to_owned(),
                    },
                    None,
                    scored_out,
                );
                let final_suffix_stages =
                    build_suffix_fold_stages(&final_suffix_cfg, &prep_layout, target)?;
                suffix_layout = final_suffix_stages.layout.clone();
                let final_counter = budget.enable_work_counters.then(|| {
                    emit_accum_counters_stage(
                        &spec.program_name,
                        compact_stages.layout.count_scalar,
                    )
                });
                let final_prog = assemble_tile_program(
                    &format!("{}_final", spec.program_name),
                    spec,
                    target,
                    &prep_scratch,
                    row_extrema_scratch.as_ref(),
                    bounded_bounds_stage,
                    &compact_stages.local_offsets_scratch,
                    &compact_stages.group_counts_scratch,
                    &compact_stages.group_offsets_scratch,
                    compact_stages.local_scan_stage,
                    compact_stages.group_offsets_stage,
                    compact_stages.scatter_stage,
                    final_suffix_stages,
                    final_counter,
                )?;
                (bounded_prog, Some(final_prog))
            } else {
                (None, None)
            };

            Ok(SpaceOptStagedBundle::BoundedTiled {
                plan: tile_plan.clone(),
                spec: spec.clone(),
                prep_layout,
                bounds_layout,
                compact_layout: compact_stages.layout,
                suffix_layout,
                prep_program,
                seed_tile_program,
                bounded_tile_program,
                final_tile_program,
                enable_work_counters: budget.enable_work_counters,
            })
        }
    }
}
