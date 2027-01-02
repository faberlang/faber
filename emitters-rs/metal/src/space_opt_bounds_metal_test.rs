//! Metal MSL emission inspection tests for `space_opt_bounds` (`#3102`).

use crate::document::emit_metal_programs_with_taken;
use radix_kir::Target;
use radix_kir_lower::space_opt_bounds::{SpaceOptPrefixBoundsConfig, build_prefix_bounds_program};
use radix_kir_lower::space_opt_prep::{SpaceOptPrepConfig, SpaceOptPrepSource};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorSlice, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding,
    MirDevicePairFactor, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirLocalId,
};

fn slice(offset_cells: u64, len_cells: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * 8,
        len_bytes: len_cells * 8,
    }
}

fn extended_dials_metal_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I64,
            has_fallback: false,
        },
        ordered_extents: vec![4, 3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1, 9]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -200, hi: 650 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -250, hi: 700 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 4,
                slice: slice(1, 4),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -108, hi: 405 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 3,
                slice: slice(5, 3),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                proven_range: MirDeviceIntRange { lo: -18, hi: 18 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 2,
                slice: slice(8, 2),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
            },
        ],
        pairs: vec![
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 1,
                left_extent: 4,
                right_extent: 3,
                slice: slice(10, 12),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 1,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -54, hi: 0 },
            },
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 2,
                left_extent: 4,
                right_extent: 2,
                slice: slice(22, 8),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 2,
                    coeff: 10,
                }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 180 },
            },
            MirDevicePairFactor {
                left_axis: 1,
                right_axis: 2,
                left_extent: 3,
                right_extent: 2,
                slice: slice(30, 6),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 1,
                    right_axis: 2,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 0 },
            },
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 36,
            padded_total_bytes: 288,
        },
    }
}

#[test]
fn space_opt_6_4_metal_emits_bounded_row_extrema_and_prefix_flags() {
    let metal = Target::metal();

    let mut min_cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_metal_plan(MirDeviceSpaceExtremumOp::Min),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dials_min_bounds", 4096),
        1,
        4,
        4096,
    );
    min_cfg.bounds_output_name = Some("prefix_bounds".to_owned());

    let mut max_cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_metal_plan(MirDeviceSpaceExtremumOp::Max),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("dials_max_bounds", 4096),
        1,
        4,
        4096,
    );
    max_cfg.bounds_output_name = Some("prefix_bounds".to_owned());

    let (min_prog, _) = build_prefix_bounds_program(&min_cfg, &metal).expect("min program");
    let (max_prog, _) = build_prefix_bounds_program(&max_cfg, &metal).expect("max program");

    let emitted =
        emit_metal_programs_with_taken(&[(min_prog, metal.clone()), (max_prog, metal)], &[])
            .expect("Metal MSL emission must succeed");
    assert_eq!(emitted.len(), 2);

    // Inspect Min program
    let min_msl = &emitted[0].msl;
    assert_eq!(
        emitted[0].entries.len(),
        3,
        "expected 3 stage entries:\n{min_msl}"
    );
    assert_eq!(
        min_msl.matches("kernel void ").count(),
        3,
        "expected prep, row_extrema, and prefix_bounds kernels:\n{min_msl}"
    );
    assert!(
        min_msl.contains("kir_dials_min_bounds_prep")
            && min_msl.contains("kir_dials_min_bounds_row_extrema")
            && min_msl.contains("kir_dials_min_bounds_prefix_bounds"),
        "missing expected stage kernel names:\n{min_msl}"
    );

    // Row extrema stage checks: bounded guard against 3ul and single write to x_row_extrema
    let re_start = min_msl
        .find("kernel void kir_dials_min_bounds_row_extrema")
        .expect("row_extrema kernel");
    let pb_start = min_msl
        .find("kernel void kir_dials_min_bounds_prefix_bounds")
        .expect("prefix_bounds kernel");
    let re_body = &min_msl[re_start..pb_start];
    assert!(
        re_body.contains("< 3ul"),
        "row_extrema missing guard < 3ul:\n{re_body}"
    );
    assert_eq!(
        re_body.matches("x_row_extrema[").count(),
        1,
        "row_extrema must have single store to x_row_extrema:\n{re_body}"
    );

    // Prefix bounds stage checks: tile guard (< 4ul) and global prefix tail guard precede table reads
    let pb_body = &min_msl[pb_start..];
    let tile_guard_pos = pb_body
        .find("< 4ul")
        .expect("prefix_bounds missing tile guard < 4ul");
    let tail_guard_pos = pb_body
        .find("kir_stage_scalar_2 < 4ul")
        .expect("prefix_bounds missing global prefix tail guard");
    let factor_read_pos = pb_body
        .find("x_factor_table[")
        .expect("prefix_bounds must read x_factor_table");
    let re_read_pos = pb_body
        .find("x_row_extrema[")
        .expect("prefix_bounds must read x_row_extrema");
    assert!(
        tile_guard_pos < tail_guard_pos
            && tail_guard_pos < factor_read_pos
            && tail_guard_pos < re_read_pos,
        "tile and tail guards must precede factor_table and row_extrema reads:\n{pb_body}"
    );
    assert!(
        pb_body.contains("long") && pb_body.contains("<="),
        "expected signed long arithmetic and <= retention comparison in Min prefix_bounds:\n{pb_body}"
    );
    assert_eq!(
        pb_body.matches("b_survivor_flags[").count(),
        2,
        "expected exact 2 mutually exclusive flag writes (active branch + tail branch 0u):\n{pb_body}"
    );
    assert!(
        pb_body.contains("= (uint)0u;"),
        "tail branch must set b_survivor_flags[slot] = 0u:\n{pb_body}"
    );

    // Inspect Max program for >= retention comparison
    let max_msl = &emitted[1].msl;
    let max_pb_start = max_msl
        .find("kernel void kir_dials_max_bounds_prefix_bounds")
        .expect("max prefix_bounds kernel");
    let max_pb_body = &max_msl[max_pb_start..];
    assert!(
        max_pb_body.contains(">="),
        "expected >= retention comparison in Max prefix_bounds:\n{max_pb_body}"
    );
}
