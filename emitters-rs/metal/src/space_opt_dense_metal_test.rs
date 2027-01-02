//! Metal MSL emission inspection tests for `space_opt_dense` (`#3101`).

use crate::document::emit_metal_programs_with_taken;
use radix_kir::Target;
use radix_kir::build::expr::{and, eq, lit_u64, not};
use radix_kir::ir::VarId;
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_dense::{
    SpaceOptDenseConfig, SpaceOptDenseMembership, build_dense_space_fold,
};
use radix_kir_lower::space_opt_prep::{SpaceOptPrepConfig, SpaceOptPrepSource};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorSlice, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding,
    MirDevicePairFactor, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirLocalId,
};

fn slice(offset_cells: u64, len_cells: u64, cb: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cb,
        len_bytes: len_cells * cb,
    }
}

fn metal_grid_576_plan(
    op: MirDeviceSpaceExtremumOp,
    width: MirDeviceIntWidth,
) -> MirDeviceSpaceFactorPlan {
    let cb = width.bytes();
    let extents = vec![12u64, 8, 6];
    let total_cells = 1 + 12 + 8 + 6;
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: width,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 }
        }
    };
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding,
        ordered_extents: extents,
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::Range {
                start: -4,
                step: 1,
                len: 12,
            },
            MirDeviceAxisDomain::Range {
                start: -3,
                step: 1,
                len: 8,
            },
            MirDeviceAxisDomain::Range {
                start: -2,
                step: 1,
                len: 6,
            },
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: width,
        accumulator_width: width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -100, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 200 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: -5 }],
            proven_range: MirDeviceIntRange { lo: -5, hi: -5 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 12,
                slice: slice(1, 12, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 49 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 8,
                slice: slice(13, 8, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 1 }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 16 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 6,
                slice: slice(21, 6, cb),
                terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 1 }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 9 },
            },
        ],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: total_cells,
            padded_total_bytes: total_cells * cb,
        },
    }
}

#[test]
fn space_opt_6_3_metal_emits_signed_stable_dense_fold_without_full_grid_buffer() {
    let metal = Target::metal();

    // 1. Scalar Min (I64) over 576-point grid (W=8, wg=64).
    let min_plan = metal_grid_576_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
    let mut min_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: min_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dense_min_576", 4096),
        "out",
        radix_kir::ScalarType::I64,
        16384,
    );
    min_cfg.result_presence_name = Some("present".to_owned());
    min_cfg.workgroup_x_override = Some(64);
    min_cfg.max_workgroups = 8;

    let (min_prog, min_sum) =
        build_dense_space_fold(&min_cfg, &metal).expect("build metal min dense fold");
    assert_eq!(min_sum.stage_count, 3);
    assert_eq!(min_sum.capacity, 576);
    assert_eq!(min_sum.workgroup_x, 64);
    assert_eq!(min_sum.workgroups, 8);
    assert_eq!(min_sum.prep_layout.padded_total_bytes, 27 * 8);
    assert_eq!(min_sum.partials_scratch_bytes, 8 * (4 + 8 + 8));
    assert_eq!(min_sum.total_scratch_bytes, 27 * 8 + 8 * 20);
    assert!(min_sum.total_scratch_bytes < 576 * 8);

    // 2. ArgMin RowMajor (I32) with coordinate hole over 576-point grid (W=8, wg=64).
    let p0 = VarId(0);
    let p1 = VarId(1);
    let p2 = VarId(2);
    let mut arg_plan =
        metal_grid_576_plan(MirDeviceSpaceExtremumOp::ArgMin, MirDeviceIntWidth::I32);
    arg_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut arg_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: arg_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dense_argmin_576", 4096),
        "out",
        radix_kir::ScalarType::I32,
        16384,
    );
    arg_cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
    arg_cfg.result_presence_name = Some("present".to_owned());
    arg_cfg.workgroup_x_override = Some(64);
    arg_cfg.max_workgroups = 8;
    arg_cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: not(and(
            eq(radix_kir::Expr::Var(p0), lit_u64(4)),
            and(
                eq(radix_kir::Expr::Var(p1), lit_u64(3)),
                eq(radix_kir::Expr::Var(p2), lit_u64(2)),
            ),
        )),
        captures: Vec::new(),
    });

    let (arg_prog, arg_sum) =
        build_dense_space_fold(&arg_cfg, &metal).expect("build metal argmin dense fold");
    assert_eq!(arg_sum.stage_count, 3);
    assert_eq!(arg_sum.total_scratch_bytes, 27 * 4 + 8 * (4 + 4 + 8));

    // 3. Pair-slice plan on [6, 5, 4] (capacity = 120, factor_table = 46 << 120) + W > combine_wg case.
    let mut dials_pair_plan =
        metal_grid_576_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
    dials_pair_plan.ordered_extents = vec![6, 5, 4];
    dials_pair_plan.axis_domains = vec![
        MirDeviceAxisDomain::Range {
            start: -2,
            step: 1,
            len: 6,
        },
        MirDeviceAxisDomain::Range {
            start: -2,
            step: 1,
            len: 5,
        },
        MirDeviceAxisDomain::Range {
            start: -1,
            step: 1,
            len: 4,
        },
    ];
    dials_pair_plan.unary = vec![
        MirDeviceUnaryFactor {
            axis: 0,
            extent: 6,
            slice: slice(1, 6, 8),
            terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 9 },
        },
        MirDeviceUnaryFactor {
            axis: 1,
            extent: 5,
            slice: slice(7, 5, 8),
            terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 4 },
        },
        MirDeviceUnaryFactor {
            axis: 2,
            extent: 4,
            slice: slice(12, 4, 8),
            terms: vec![MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 4 },
        },
    ];
    dials_pair_plan.pairs = vec![MirDevicePairFactor {
        left_axis: 0,
        right_axis: 1,
        left_extent: 6,
        right_extent: 5,
        slice: slice(16, 30, 8),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: 0,
            right_axis: 1,
            coeff: -2,
        }],
        proven_range: MirDeviceIntRange { lo: -12, hi: 12 },
    }];
    dials_pair_plan.scratch.logical_cell_count = 46;
    dials_pair_plan.scratch.padded_total_bytes = 46 * 8;
    let mut dials_pair_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: dials_pair_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dense_dials_pairs", 4096),
        "out",
        radix_kir::ScalarType::I64,
        16384,
    );
    dials_pair_cfg.result_presence_name = Some("present".to_owned());
    dials_pair_cfg.workgroup_x_override = Some(4);
    let (pairs_prog, pairs_sum) =
        build_dense_space_fold(&dials_pair_cfg, &metal).expect("build dials pairs dense fold");
    assert_eq!(pairs_sum.workgroup_x, 4);
    assert_eq!(pairs_sum.workgroups, 30);

    let w_gt_combine_plan =
        metal_grid_576_plan(MirDeviceSpaceExtremumOp::Min, MirDeviceIntWidth::I64);
    let mut w_gt_combine_cfg = SpaceOptDenseConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: w_gt_combine_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dense_w32_wg4", 4096),
        "out",
        radix_kir::ScalarType::I64,
        16384,
    );
    w_gt_combine_cfg.result_presence_name = Some("present".to_owned());
    w_gt_combine_cfg.workgroup_x_override = Some(4);
    w_gt_combine_cfg.max_workgroups = 32;
    let (w_gt_prog, w_gt_sum) =
        build_dense_space_fold(&w_gt_combine_cfg, &metal).expect("build W > combine_wg fold");
    assert_eq!(w_gt_sum.workgroup_x, 4);
    assert_eq!(w_gt_sum.workgroups, 32);

    for (prog, sum) in [
        (&min_prog, &min_sum),
        (&arg_prog, &arg_sum),
        (&pairs_prog, &pairs_sum),
        (&w_gt_prog, &w_gt_sum),
    ] {
        assert!(
            prog.scratch.iter().all(|s| s
                .len
                .literal()
                .ok()
                .flatten()
                .is_some_and(|n| n < sum.capacity)),
            "no full-grid scratch buffer allowed"
        );
    }

    let emitted = emit_metal_programs_with_taken(
        &[
            (min_prog, metal.clone()),
            (arg_prog, metal.clone()),
            (pairs_prog, metal.clone()),
            (w_gt_prog, metal),
        ],
        &[],
    )
    .expect("Metal MSL emission must succeed");
    assert_eq!(emitted.len(), 4);

    // Inspect I64 Min MSL.
    let min_msl = &emitted[0].msl;
    let arg_msl = &emitted[1].msl;

    assert_eq!(emitted[0].entries.len(), 3);
    assert_eq!(min_msl.matches("kernel void ").count(), 3);
    assert!(min_msl.contains("threadgroup long") && min_msl.contains("sh_score[64]"));
    assert!(min_msl.contains("threadgroup ulong") && min_msl.contains("sh_ord[64]"));
    assert!(min_msl.contains("threadgroup uint") && min_msl.contains("sh_valid[64]"));
    assert!(min_msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
    assert!(min_msl.contains("x_factor_table"));
    assert!(min_msl.contains("x_partial_valid"));
    assert!(min_msl.contains("x_partial_score"));
    assert!(min_msl.contains("x_partial_ordinal"));
    assert!(min_msl.contains("((ulong)v13 + (ulong)v14)") || min_msl.contains("(long)"));
    assert!(
        min_msl.contains("&& (v8 < v2))") || min_msl.contains("== v") && min_msl.contains("< v")
    );
    assert!(!min_msl.contains("[576]"));

    // Verify barriers are never nested at deep lane-divergent indentation:
    // top-level uniform barriers sit at 4-space indentation inside the kernel body.
    for line in min_msl.lines() {
        if line.contains("threadgroup_barrier(") {
            assert!(
                line.starts_with("    threadgroup_barrier("),
                "barrier must sit at uniform kernel top-level scope, got: {line:?}\n{min_msl}"
            );
        }
    }

    // Inspect I32 ArgMin MSL.
    assert_eq!(emitted[1].entries.len(), 3);
    assert_eq!(arg_msl.matches("kernel void ").count(), 3);
    assert!(arg_msl.contains("threadgroup int") && arg_msl.contains("sh_score[64]"));
    assert!(arg_msl.contains("threadgroup ulong") && arg_msl.contains("sh_ord[64]"));
    assert!(arg_msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
    assert!(arg_msl.contains("b_present[0u]"));
    assert!(!arg_msl.contains("[576]"));

    // Inspect pair-slice Dials MSL and W > combine_wg combine loop MSL.
    let pairs_msl = &emitted[2].msl;
    assert_eq!(emitted[2].entries.len(), 3);
    assert!(
        pairs_msl.contains("x_factor_table")
            && (pairs_msl.contains("16ul") || pairs_msl.contains("16u"))
    );

    let w_gt_msl = &emitted[3].msl;
    assert_eq!(emitted[3].entries.len(), 3);
    assert!(
        w_gt_msl.contains("< 32ul; v") && w_gt_msl.contains("+= 4u"),
        "combine stage must loop over W=32 partials with combine_wg=4 stride:\n{w_gt_msl}"
    );
    for line in w_gt_msl.lines() {
        if line.contains("threadgroup_barrier(") {
            assert!(
                line.starts_with("    threadgroup_barrier("),
                "barrier must sit at uniform kernel top-level scope, got: {line:?}"
            );
        }
    }

    println!(
        "space_opt_6_3 scratch: min={}B (prep={}B + partials={}B), argmin={}B, w32_wg4={}B",
        min_sum.total_scratch_bytes,
        min_sum.prep_layout.padded_total_bytes,
        min_sum.partials_scratch_bytes,
        arg_sum.total_scratch_bytes,
        w_gt_sum.total_scratch_bytes
    );
}
