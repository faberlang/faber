//! Metal MSL emission inspection tests for `space_opt_suffix` (`#3104`).

use crate::document::emit_metal_programs_with_taken;
use radix_kir::build::ProgramBuilder;
use radix_kir::build::expr::{and, eq, lit_u64, not};
use radix_kir::ir::VarId;
use radix_kir::{ScalarType, Target};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_bounds::{
    SpaceOptPrefixBoundsConfig, build_row_extrema_and_prefix_bounds_stages,
};
use radix_kir_lower::space_opt_compact::{SpaceOptCompactConfig, build_survivor_compaction_stages};
use radix_kir_lower::space_opt_dense::SpaceOptDenseMembership;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepSource, build_factor_prep_stage,
};
use radix_kir_lower::space_opt_suffix::{
    SpaceOptIncumbentBuffers, SpaceOptIncumbentSource, SpaceOptSuffixConfig,
    build_suffix_fold_program, build_suffix_fold_stages,
};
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

fn metal_dials_64_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    let cb = 8u64;
    let output_binding = match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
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
        ordered_extents: vec![8, 4, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1, 9, 10, 11, 12, 13]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3, 5]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -500, hi: 2500 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -500, hi: 2500 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 8,
                slice: slice(1, 8, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -160, hi: 900 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 4,
                slice: slice(9, 4, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                proven_range: MirDeviceIntRange { lo: -30, hi: 50 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 2,
                slice: slice(13, 2, cb),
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
                left_extent: 8,
                right_extent: 4,
                slice: slice(15, 32, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 1,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -130, hi: 10 },
            },
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 2,
                left_extent: 8,
                right_extent: 2,
                slice: slice(47, 16, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 2,
                    coeff: 10,
                }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 260 },
            },
            MirDevicePairFactor {
                left_axis: 1,
                right_axis: 2,
                left_extent: 4,
                right_extent: 2,
                slice: slice(63, 8, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 1,
                    right_axis: 2,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -20, hi: 10 },
            },
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 71,
            padded_total_bytes: 71 * cb,
        },
    }
}

#[test]
fn space_opt_6_6_metal_msl_inspection_bypasses_inactive_work_and_preserves_ordinals() {
    let metal = Target::metal();

    // 1. Standalone compacted suffix fold (tile=4, suffix_size=8, domain=64, W=4, wg=8).
    let p0 = VarId(0);
    let p1 = VarId(1);
    let p2 = VarId(2);
    let mut plan = metal_dials_64_plan(MirDeviceSpaceExtremumOp::ArgMin);
    plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let mut cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: plan.clone(),
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("suffix_64", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
    cfg.result_presence_name = Some("present".to_owned());
    cfg.scored_count_output_name = Some("scored_count".to_owned());
    cfg.incumbent = SpaceOptIncumbentSource::Buffers {
        valid_buf: "inc_v".to_owned(),
        score_buf: "inc_s".to_owned(),
        ordinal_buf: "inc_o".to_owned(),
    };
    cfg.incumbent_out = Some(SpaceOptIncumbentBuffers {
        valid_buf: "next_v".to_owned(),
        score_buf: "next_s".to_owned(),
        ordinal_buf: "next_o".to_owned(),
    });
    cfg.membership = Some(SpaceOptDenseMembership {
        coords: vec![p0, p1, p2],
        block: Vec::new(),
        value: not(and(
            eq(radix_kir::Expr::Var(p0), lit_u64(0)),
            and(
                eq(radix_kir::Expr::Var(p1), lit_u64(2)),
                eq(radix_kir::Expr::Var(p2), lit_u64(1)),
            ),
        )),
        captures: Vec::new(),
    });
    cfg.workgroup_x_override = Some(8);
    cfg.max_workgroups = 4;

    let (suffix_prog, suffix_layout) =
        build_suffix_fold_program(&cfg, &metal).expect("build metal suffix fold");
    assert_eq!(suffix_layout.prefix_count, 8);
    assert_eq!(suffix_layout.suffix_size, 8);
    assert_eq!(suffix_layout.domain_capacity, 64);
    assert_eq!(suffix_layout.workgroup_x, 8);
    assert_eq!(suffix_layout.workgroups, 4);
    // 4 * (4 + 8 + 8 + 4 + 8) = 128 partial bytes + 71 * 8 = 568 prep bytes = 696 bytes.
    assert_eq!(suffix_layout.partials_scratch_bytes, 128);
    assert_eq!(suffix_layout.total_scratch_bytes, 568 + 128);

    // 2. Full composed 6-stage search (prep + row_extrema + prefix_bounds + compact + suffix_partials + combine).
    let comp_plan = metal_dials_64_plan(MirDeviceSpaceExtremumOp::ArgMin);
    let comp_source = SpaceOptPrepSource::FromMirPlan {
        plan: comp_plan,
        capture_names: Vec::new(),
    };
    let comp_prep_cfg = SpaceOptPrepConfig::new("search_64", 4096);
    let (factor_scratch, prep_stage, prep_layout) =
        build_factor_prep_stage(&comp_source, &comp_prep_cfg, &metal).expect("prep");

    let mut bounds_cfg =
        SpaceOptPrefixBoundsConfig::new(comp_source.clone(), comp_prep_cfg.clone(), 1, 8, 16384);
    bounds_cfg.workgroup_x_override = Some(8);
    let (re_scratch, re_stage, pb_stage, _) =
        build_row_extrema_and_prefix_bounds_stages(&bounds_cfg, &prep_layout, &metal)
            .expect("bounds");

    let mut compact_cfg = SpaceOptCompactConfig::new("search_64", 8, 16384);
    compact_cfg.workgroup_x_override = Some(8);
    let compact_stages = build_survivor_compaction_stages(&compact_cfg, &metal).expect("compact");

    let mut comp_suffix_cfg = SpaceOptSuffixConfig::new(
        comp_source,
        comp_prep_cfg.clone(),
        1,
        8,
        "out",
        ScalarType::I64,
        16384,
    );
    comp_suffix_cfg.arg_coords = ArgCoords::RowMajor { rank: 3 };
    comp_suffix_cfg.result_presence_name = Some("present".to_owned());
    comp_suffix_cfg.scored_count_output_name = Some("scored_count".to_owned());
    comp_suffix_cfg.workgroup_x_override = Some(8);
    comp_suffix_cfg.max_workgroups = 4;
    let comp_suffix_stages =
        build_suffix_fold_stages(&comp_suffix_cfg, &prep_layout, &metal).expect("suffix stages");

    let mut pb = ProgramBuilder::new("search_64", &metal, comp_prep_cfg.tier);
    pb.determinism(comp_prep_cfg.determinism);
    pb.scratch(
        &factor_scratch.name,
        factor_scratch.elem,
        factor_scratch.len,
        factor_scratch.init,
    );
    if let Some(re) = re_scratch {
        pb.scratch(&re.name, re.elem, re.len, re.init);
    }
    for cs in [
        &compact_stages.local_offsets_scratch,
        &compact_stages.group_counts_scratch,
        &compact_stages.group_offsets_scratch,
    ] {
        pb.scratch(&cs.name, cs.elem.clone(), cs.len.clone(), cs.init);
    }
    comp_suffix_stages.declare_scratches_on(&mut pb);

    let mut composed_prog = pb.build();
    composed_prog.stages.push(prep_stage);
    if let Some(re) = re_stage {
        composed_prog.stages.push(re);
    }
    composed_prog.stages.push(pb_stage);
    composed_prog.stages.push(compact_stages.local_scan_stage);
    composed_prog
        .stages
        .push(compact_stages.group_offsets_stage);
    composed_prog.stages.push(compact_stages.scatter_stage);
    composed_prog
        .stages
        .push(comp_suffix_stages.suffix_partials_stage);
    composed_prog.stages.push(comp_suffix_stages.combine_stage);

    for prog in [&suffix_prog, &composed_prog] {
        assert!(
            prog.scratch.iter().all(|s| s
                .len
                .literal()
                .ok()
                .flatten()
                .is_some_and(|n| n > 0 && n <= 71)),
            "no full-grid candidate buffer allowed"
        );
    }

    let emitted = emit_metal_programs_with_taken(
        &[(suffix_prog, metal.clone()), (composed_prog, metal.clone())],
        &[],
    )
    .expect("Metal MSL emission");
    assert_eq!(emitted.len(), 2);

    let suffix_msl = &emitted[0].msl;
    assert_eq!(emitted[0].entries.len(), 3);
    assert_eq!(suffix_msl.matches("kernel void ").count(), 3);

    let sp_start = suffix_msl
        .find("kernel void kir_suffix_64_suffix_partials")
        .expect("suffix_partials kernel");
    let cb_start = suffix_msl
        .find("kernel void kir_suffix_64_combine")
        .expect("combine kernel");
    let sp_body = &suffix_msl[sp_start..cb_start];
    let cb_body = &suffix_msl[cb_start..];

    // Real bypass of inactive work: reads b_active_count first, scales by suffix_size (8ul),
    // never uses full-grid capacity (64ul) as loop bound, and dereferences b_survivor_ids only inside the active loop!
    let active_pos = sp_body.find("b_active_count[").expect("reads active_count");
    let for_pos = sp_body.find("for (").expect("active work loop");
    let surv_pos = sp_body
        .find("b_survivor_ids[")
        .expect("reads survivor_ids inside active loop");
    assert!(
        active_pos < for_pos && for_pos < surv_pos,
        "must read active_count before loop and survivor_ids only inside active loop:\n{sp_body}"
    );
    assert!(
        sp_body.contains("* (ulong)8ul") || sp_body.contains("* (uint)8ul"),
        "must scale active count and orig_prefix_id by suffix_size (8ul):\n{sp_body}"
    );
    assert!(
        sp_body.contains("b_survivor_ids[") && sp_body.contains("* (uint)8ul)) + (uint)"),
        "must compute source_ord from survivor_ids[slot] * suffix_size + suffix_idx:\n{sp_body}"
    );
    assert!(
        !sp_body.contains("< 64ul"),
        "must NOT use static full-grid capacity 64ul as loop bound:\n{sp_body}"
    );

    // Zero pre-barrier kir_fault_write in suffix_partials; uniform barrier placement in both stages.
    assert!(
        !sp_body.contains("kir_fault_write"),
        "suffix_partials must never fault before barriers:\n{sp_body}"
    );
    for (stage_name, body) in [("suffix_partials", sp_body), ("combine", cb_body)] {
        for line in body.lines() {
            if line.contains("threadgroup_barrier(") {
                assert!(
                    line.starts_with("    threadgroup_barrier("),
                    "{stage_name} barrier must sit at uniform kernel top-level scope: {line:?}\n{body}"
                );
            }
        }
    }
    let last_cb_barrier = cb_body
        .rfind("threadgroup_barrier(")
        .expect("combine barrier");
    let cb_fault = cb_body
        .find("kir_fault_write")
        .expect("combine post-barrier fault check");
    assert!(
        last_cb_barrier < cb_fault,
        "combine fault must occur strictly after all barriers:\n{cb_body}"
    );

    // Verify signed widths and composed 8-kernel MSL output.
    assert!(sp_body.contains("long") && sp_body.contains("ulong"));
    let composed_msl = &emitted[1].msl;
    assert_eq!(emitted[1].entries.len(), 8);
    assert_eq!(composed_msl.matches("kernel void ").count(), 8);
    assert!(
        composed_msl.contains("kir_search_64_suffix_partials")
            && composed_msl.contains("kir_search_64_combine")
    );

    // 3. Rank-2 [4, 3] pair(0, 1) and unit-suffix [4, 1] unary[0] on Metal (wg=8):
    // prove zero pre-barrier kir_fault_write via exact source_ord Facts bounds.
    let rank2_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::ArgMin,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ArgPointCoordinates { rank: 2 },
        ordered_extents: vec![4, 3],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1)],
        term_binder: MirLocalId(2),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![1, 2, 3, 4]),
            MirDeviceAxisDomain::ExplicitValues(vec![5, 2, 4]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -100, hi: 100 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 100 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 10 }],
            proven_range: MirDeviceIntRange { lo: 10, hi: 10 },
        },
        unary: Vec::new(),
        pairs: vec![MirDevicePairFactor {
            left_axis: 0,
            right_axis: 1,
            left_extent: 4,
            right_extent: 3,
            slice: slice(1, 12, 8),
            terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                left_axis: 0,
                right_axis: 1,
                coeff: -2,
            }],
            proven_range: MirDeviceIntRange { lo: -40, hi: 0 },
        }],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 13,
            padded_total_bytes: 104,
        },
    };
    let mut r2_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: rank2_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("r2_pair", 4096),
        1,
        3,
        "out",
        ScalarType::I64,
        16384,
    );
    r2_cfg.result_presence_name = Some("present".to_owned());
    r2_cfg.workgroup_x_override = Some(8);
    let (r2_prog, _) = build_suffix_fold_program(&r2_cfg, &metal).expect("r2 pair metal");

    let unit_plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::ArgMin,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ArgPointCoordinates { rank: 2 },
        ordered_extents: vec![4, 1],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1)],
        term_binder: MirLocalId(2),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![5, -3, 2, -4]),
            MirDeviceAxisDomain::ExplicitValues(vec![0]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -20, hi: 20 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -20, hi: 20 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, 8),
            terms: vec![MirDeviceFactorTerm::Constant { value: 0 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        },
        unary: vec![MirDeviceUnaryFactor {
            axis: 0,
            extent: 4,
            slice: slice(1, 4, 8),
            terms: vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 1 }],
            proven_range: MirDeviceIntRange { lo: -4, hi: 5 },
        }],
        pairs: Vec::new(),
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 5,
            padded_total_bytes: 40,
        },
    };
    let mut unit_cfg = SpaceOptSuffixConfig::new(
        SpaceOptPrepSource::FromMirPlan {
            plan: unit_plan,
            capture_names: Vec::new(),
        },
        SpaceOptPrepConfig::new("unit_sfx", 4096),
        1,
        4,
        "out",
        ScalarType::I64,
        16384,
    );
    unit_cfg.result_presence_name = Some("present".to_owned());
    unit_cfg.workgroup_x_override = Some(8);
    let (unit_prog, _) = build_suffix_fold_program(&unit_cfg, &metal).expect("unit suffix metal");

    let extra_msl =
        emit_metal_programs_with_taken(&[(r2_prog, metal.clone()), (unit_prog, metal)], &[])
            .expect("rank2/unit Metal MSL emission");
    for (label, em) in [("r2_pair", &extra_msl[0]), ("unit_sfx", &extra_msl[1])] {
        let sp = em
            .msl
            .find(&format!("kernel void kir_{label}_suffix_partials"))
            .expect("suffix_partials");
        let cb = em
            .msl
            .find(&format!("kernel void kir_{label}_combine"))
            .expect("combine");
        assert!(
            !em.msl[sp..cb].contains("kir_fault_write"),
            "{label} suffix_partials must have zero kir_fault_write:\n{}",
            &em.msl[sp..cb]
        );
    }

    println!(
        "space_opt_6_6 Metal suffix scratch: total={}B (prep={}B + partials={}B)",
        suffix_layout.total_scratch_bytes,
        suffix_layout.prep_layout.padded_total_bytes,
        suffix_layout.partials_scratch_bytes,
    );
}
