//! Fail-closed validation and external composition tests for `space_opt_bounds` (`#3102`).
//! Zero embedded Faber source.

use crate::space_opt_bounds::{
    SpaceOptBoundsError, SpaceOptPrefixBoundsConfig, build_prefix_bounds_program,
    build_row_extrema_and_prefix_bounds_stages,
};
use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepSource, SpaceOptRowAtom,
    SpaceOptRowResidual, build_factor_prep_stage,
};
use radix_kir::{ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run as run_oracle};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId,
};
use std::collections::BTreeMap;

fn slice(offset_cells: u64, len_cells: u64, cell_bytes: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cell_bytes,
        len_bytes: len_cells * cell_bytes,
    }
}

fn extended_dials_plan(width: MirDeviceIntWidth) -> MirDeviceSpaceFactorPlan {
    let cb = width.bytes();
    let u = |axis, extent, off, terms, lo, hi| MirDeviceUnaryFactor {
        axis,
        extent,
        slice: slice(off, extent, cb),
        terms,
        proven_range: MirDeviceIntRange { lo, hi },
    };
    let p = |l, r, le, re, off, coeff, lo, hi| MirDevicePairFactor {
        left_axis: l,
        right_axis: r,
        left_extent: le,
        right_extent: re,
        slice: slice(off, le * re, cb),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    };
    MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: width,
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
        table_cell_width: width,
        accumulator_width: width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -200, hi: 650 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -250, hi: 700 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            u(
                0,
                4,
                1,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                -108,
                405,
            ),
            u(
                1,
                3,
                5,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                -18,
                18,
            ),
            u(
                2,
                2,
                8,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                -24,
                20,
            ),
        ],
        pairs: vec![
            p(0, 1, 4, 3, 10, -2, -54, 0),
            p(0, 2, 4, 2, 22, 10, 0, 180),
            p(1, 2, 3, 2, 30, -2, -12, 0),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 36,
            padded_total_bytes: 36 * cb,
        },
    }
}

fn overflow_probe_plan(
    width: MirDeviceIntWidth,
    u1_val: i64,
    u2_val: i64,
    p12_val: i64,
    hull: (i64, i64),
    score: (i64, i64),
) -> MirDeviceSpaceFactorPlan {
    let mut plan = extended_dials_plan(width);
    let set_c = |val: i64| vec![MirDeviceFactorTerm::Constant { value: val }];
    plan.constant.terms = set_c(0);
    plan.constant.proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    plan.unary[0].terms = set_c(0);
    plan.unary[0].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    plan.unary[1].terms = set_c(u1_val);
    plan.unary[1].proven_range = MirDeviceIntRange {
        lo: u1_val,
        hi: u1_val,
    };
    plan.unary[2].terms = set_c(u2_val);
    plan.unary[2].proven_range = MirDeviceIntRange {
        lo: u2_val,
        hi: u2_val,
    };
    plan.pairs[0].terms = set_c(0);
    plan.pairs[0].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    plan.pairs[1].terms = set_c(0);
    plan.pairs[1].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    plan.pairs[2].terms = set_c(p12_val);
    plan.pairs[2].proven_range = MirDeviceIntRange {
        lo: p12_val,
        hi: p12_val,
    };
    plan.proven_intermediate_hull = MirDeviceIntRange {
        lo: hull.0,
        hi: hull.1,
    };
    plan.proven_score_range = MirDeviceIntRange {
        lo: score.0,
        hi: score.1,
    };
    plan
}

fn build_cfg(
    plan: MirDeviceSpaceFactorPlan,
    split_depth: usize,
    tile_len: u64,
    max_scratch_bytes: u64,
    allow_masked: bool,
) -> SpaceOptPrefixBoundsConfig {
    let mut cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("bounds_val", 4096),
        split_depth,
        tile_len,
        max_scratch_bytes,
    );
    cfg.allow_masked_dense_table_reads = allow_masked;
    cfg
}

#[test]
fn space_opt_6_4_rejects_unsafe_widths_overflow_mask_split_tile_wgsl_row_residuals_or_budget() {
    let metal = Target::metal();
    let wgsl = Target::wgsl();
    let plan = extended_dials_plan(MirDeviceIntWidth::I64);

    // 1. I32 prefix-bound intermediate overflow even when prep's slice-order sum fits I32
    let i32_ov = overflow_probe_plan(
        MirDeviceIntWidth::I32,
        1_500_000_000,
        -1_400_000_000,
        1_500_000_000,
        (-1_500_000_000, 2_000_000_000),
        (1_500_000_000, 1_700_000_000),
    );
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(i32_ov, 1, 4, 4096, false), &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 2. I64 prefix-bound intermediate overflow near i64::MAX
    let big64 = 6_000_000_000_000_000_000i64;
    let i64_ov = overflow_probe_plan(
        MirDeviceIntWidth::I64,
        big64,
        -5_500_000_000_000_000_000,
        big64,
        (i64::MIN, i64::MAX),
        (0, i64::MAX),
    );
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(i64_ov, 1, 4, 4096, false), &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 3. device_max_bits > 64 and I64 rejected on Target::wgsl() (no Feature::Int64)
    let mut dev128 = plan.clone();
    dev128.device_max_bits = 128;
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(dev128, 1, 4, 4096, false), &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(plan.clone(), 1, 4, 4096, false), &wgsl),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 4. I32 RowResiduals rejected (not statically range-proven for prefix bounds)
    let mut axis_atoms = BTreeMap::new();
    axis_atoms.insert(0, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let mut rr_i32_plan = extended_dials_plan(MirDeviceIntWidth::I32);
    rr_i32_plan.device_max_bits = 32;
    let rr_i32_cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::RowResiduals {
            plan: rr_i32_plan,
            capture_names: Vec::new(),
            row_extent: 1,
            scalar_constant: 0,
            residuals: vec![SpaceOptRowResidual {
                weight: None,
                constant_atoms: Vec::new(),
                axis_atoms,
            }],
        },
        SpaceOptPrepConfig::new("rr_i32", 4096),
        1,
        4,
        4096,
    );
    assert!(matches!(
        build_prefix_bounds_program(&rr_i32_cfg, &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 4b. I32 FromMirPlan with runtime capture terms (ScalarCapture) rejected
    let mut cap_i32_plan = extended_dials_plan(MirDeviceIntWidth::I32);
    cap_i32_plan.device_max_bits = 32;
    cap_i32_plan.captures.push(MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I32,
        },
    });
    cap_i32_plan
        .constant
        .terms
        .push(MirDeviceFactorTerm::ScalarCapture {
            capture: MirFactorCaptureId(0),
            coeff: 1,
        });
    let cap_i32_cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: cap_i32_plan,
            capture_names: vec!["bias".to_owned()],
        },
        SpaceOptPrepConfig::new("cap_i32", 4096),
        1,
        4,
        4096,
    );
    assert!(matches!(
        build_prefix_bounds_program(&cap_i32_cfg, &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 5. PredicateHelper requires explicit allow_masked_dense_table_reads
    let mut masked_plan = plan.clone();
    masked_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(masked_plan.clone(), 1, 4, 4096, false), &metal),
        Err(SpaceOptBoundsError::MaskedReadRequiresGuard)
    ));
    assert!(build_prefix_bounds_program(&build_cfg(masked_plan, 1, 4, 4096, true), &metal).is_ok());

    // 6. Invalid split_depth, tile_len, and tight scratch budget
    for bad_split in [0usize, 3usize] {
        assert!(matches!(
            build_prefix_bounds_program(
                &build_cfg(plan.clone(), bad_split, 4, 4096, false),
                &metal
            ),
            Err(SpaceOptBoundsError::InvalidSplitDepth { .. })
        ));
    }
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(plan.clone(), 1, 0, 4096, false), &metal),
        Err(SpaceOptBoundsError::InvalidTileLen { tile_len: 0 })
    ));
    assert!(matches!(
        build_prefix_bounds_program(&build_cfg(plan, 1, 4, 327, false), &metal),
        Err(SpaceOptBoundsError::ScratchBudgetExceeded {
            required_bytes: 328,
            budget_bytes: 327
        })
    ));
}

#[test]
fn space_opt_6_4_external_prep_layout_composition_validates_and_rejects_tampered_layouts() {
    let metal = Target::metal();
    let plan = extended_dials_plan(MirDeviceIntWidth::I64);
    let cfg = build_cfg(plan, 1, 4, 4096, false);
    let (_, _, prep_layout) =
        build_factor_prep_stage(&cfg.prep_source, &cfg.prep_config, &metal).expect("prep");

    // Valid external composition succeeds and validates KIR
    let (re_scratch, re_stage, pb_stage, composed_layout) =
        build_row_extrema_and_prefix_bounds_stages(&cfg, &prep_layout, &metal)
            .expect("valid external composition");
    assert!(re_scratch.is_some() && re_stage.is_some());
    assert_eq!(composed_layout.total_scratch_bytes, 328);
    assert!(pb_stage.kernel().is_some());

    // 1. Mismatched cell_scalar / acc_scalar widths
    let mut bad_width = prep_layout.clone();
    bad_width.cell_scalar = ScalarType::I32;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &bad_width, &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));
    let mut bad_acc = prep_layout.clone();
    bad_acc.acc_scalar = ScalarType::I32;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &bad_acc, &metal),
        Err(SpaceOptBoundsError::UnsupportedWidthOrOverflow { .. })
    ));

    // 2. Dropped / corrupted slices
    let mut dropped_unary = prep_layout.clone();
    dropped_unary.unary_slices.pop();
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &dropped_unary, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));
    let mut bad_pair_off = prep_layout.clone();
    bad_pair_off.pair_slices[2].offset_cells = 31;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &bad_pair_off, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));
    let mut bad_const_off = prep_layout.clone();
    bad_const_off.constant_offset = 1;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &bad_const_off, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));

    // 3. Spoofed padded_total_bytes / logical_cell_count
    let mut spoofed_bytes = prep_layout.clone();
    spoofed_bytes.padded_total_bytes = 0;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &spoofed_bytes, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));
    let mut spoofed_cells = prep_layout.clone();
    spoofed_cells.logical_cell_count = 100;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &spoofed_cells, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));

    // 4. Mismatched scratch_name / empty program_name
    let mut bad_scratch_name = prep_layout.clone();
    bad_scratch_name.scratch_name = "other_table".to_owned();
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cfg, &bad_scratch_name, &metal),
        Err(SpaceOptBoundsError::InvalidParameterName(_))
    ));
    let mut empty_prog = cfg.clone();
    empty_prog.prep_config.program_name.clear();
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&empty_prog, &prep_layout, &metal),
        Err(SpaceOptBoundsError::InvalidParameterName(_))
    ));

    // 5. Mismatched captures
    let mut cap_plan = extended_dials_plan(MirDeviceIntWidth::I64);
    cap_plan.captures.push(MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I64,
        },
    });
    let cap_cfg = SpaceOptPrefixBoundsConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: cap_plan,
            capture_names: vec!["scale".to_owned()],
        },
        SpaceOptPrepConfig::new("cap_val", 4096),
        1,
        4,
        4096,
    );
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&cap_cfg, &prep_layout, &metal),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidCapture(_)
        ))
    ));

    // 6. Plan max_address_bytes and alignment/padded_total_bytes invariants respected
    let mut tight_addr = extended_dials_plan(MirDeviceIntWidth::I64);
    tight_addr.scratch.max_address_bytes = 300;
    let tight_addr_cfg = build_cfg(tight_addr, 1, 4, 4096, false);
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(&tight_addr_cfg, &prep_layout, &metal),
        Err(SpaceOptBoundsError::AddressLimitExceeded {
            required_bytes: 328,
            limit_bytes: 300
        })
    ));

    let mut both_bad_align_plan = extended_dials_plan(MirDeviceIntWidth::I64);
    both_bad_align_plan.scratch.alignment_bytes = 4;
    let mut both_bad_align_layout = prep_layout.clone();
    both_bad_align_layout.alignment_bytes = 4;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(
            &build_cfg(both_bad_align_plan, 1, 4, 4096, false),
            &both_bad_align_layout,
            &metal,
        ),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidAlignment(4)
        ))
    ));

    let mut both_under_pad_plan = extended_dials_plan(MirDeviceIntWidth::I64);
    both_under_pad_plan.scratch.padded_total_bytes = 128;
    let mut both_under_pad_layout = prep_layout;
    both_under_pad_layout.padded_total_bytes = 128;
    assert!(matches!(
        build_row_extrema_and_prefix_bounds_stages(
            &build_cfg(both_under_pad_plan, 1, 4, 4096, false),
            &both_under_pad_layout,
            &metal,
        ),
        Err(SpaceOptBoundsError::Prep(
            SpaceOptPrepError::InvalidSliceLayout(_)
        ))
    ));
}

#[test]
fn space_opt_6_4_buffer_incumbent_matches_scalar_incumbent() {
    let clif_target = Target::cranelift();
    let metal_target = Target::metal();
    let plan = extended_dials_plan(MirDeviceIntWidth::I64);
    let mut cfg = build_cfg(plan.clone(), 1, 4, 4096, true);
    cfg.bounds_output_name = Some("prefix_bounds".to_owned());
    cfg.incumbent_buffers = Some(("inc_valid_buf".to_owned(), "inc_score_buf".to_owned()));

    let (clif_prog, clif_layout) = build_prefix_bounds_program(&cfg, &clif_target).expect("clif");
    let (metal_prog, _) = build_prefix_bounds_program(&cfg, &metal_target).expect("metal");
    assert_eq!(metal_prog.stages.len(), clif_prog.stages.len());

    let mut mem = Memory::new()
        .with_buffer("survivor_flags", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("prefix_bounds", Buffer::zeroed(ScalarType::I64, 4))
        .with_buffer("inc_valid_buf", Buffer::from_u32(&[1]))
        .with_buffer(
            "inc_score_buf",
            Buffer::from_bytes(ScalarType::I64, 10i64.to_le_bytes().to_vec()),
        )
        .with_scalar("prefix_offset", Value::Int(0));
    let exec = run_oracle(&clif_prog, &mut mem).expect("oracle run");
    assert_eq!(exec.fault, None);
    let got_bounds: Vec<i64> = mem.buffers["prefix_bounds"]
        .bytes()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect();
    let expected_flags: Vec<u32> = got_bounds
        .iter()
        .map(|&bound| u32::from(bound <= 10))
        .collect();
    assert_eq!(
        mem.buffers["survivor_flags"].u32s(),
        expected_flags.as_slice()
    );
    assert_eq!(clif_layout.total_prefixes, 4);

    // Confirm identical results against the scalar-param incumbent path.
    let scalar_cfg = build_cfg(plan, 1, 4, 4096, true);
    let (scalar_prog, _) = build_prefix_bounds_program(&scalar_cfg, &clif_target).expect("scalar");
    let mut scalar_mem = Memory::new()
        .with_buffer("survivor_flags", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("prefix_bounds", Buffer::zeroed(ScalarType::I64, 4))
        .with_scalar("prefix_offset", Value::Int(0))
        .with_scalar("incumbent_valid", Value::Int(1))
        .with_scalar("incumbent_score", Value::Int(10));
    let scalar_exec = run_oracle(&scalar_prog, &mut scalar_mem).expect("scalar oracle");
    assert_eq!(scalar_exec.fault, None);
    assert_eq!(
        mem.buffers["survivor_flags"].u32s(),
        scalar_mem.buffers["survivor_flags"].u32s()
    );

    let mut dup_cfg = cfg;
    dup_cfg.incumbent_buffers = Some(("survivor_flags".to_owned(), "inc_score_buf".to_owned()));
    assert!(build_prefix_bounds_program(&dup_cfg, &clif_target).is_err());
}
