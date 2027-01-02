//! End-to-end tests for staged device space-optimization dispatch (`#3105`).
//! Zero embedded Faber source — real `.fab` compilation uses static fixtures under
//! `tests/fixtures/space_opt_6_7/`.

use super::executor::{CompiledCpuKirSpaceOpt, SpaceOptInvokeInputs};
use super::plan::{
    SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptDeviceRoutePreference,
    plan_device_space_opt_route,
};
use super::program::{build_bounded_single_program, build_staged_bundle};
use super::{SpaceOptDispatchError, SpaceOptDispatchSpec, SpaceOptExecutedRouteKind};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use radix_kir::{ScalarType, Target};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId,
};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn slice(offset_cells: u64, len_cells: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * 8,
        len_bytes: len_cells * 8,
    }
}

pub(super) fn u_factor(
    axis: u32,
    extent: u64,
    off: u64,
    terms: Vec<MirDeviceFactorTerm>,
    lo: i64,
    hi: i64,
) -> MirDeviceUnaryFactor {
    MirDeviceUnaryFactor {
        axis,
        extent,
        slice: slice(off, extent),
        terms,
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

pub(super) fn p_factor(
    l: u32,
    r: u32,
    le: u64,
    re: u64,
    off: u64,
    coeff: i64,
    lo: i64,
    hi: i64,
) -> MirDevicePairFactor {
    MirDevicePairFactor {
        left_axis: l,
        right_axis: r,
        left_extent: le,
        right_extent: re,
        slice: slice(off, le * re),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo, hi },
    }
}

fn output_binding_for(op: MirDeviceSpaceExtremumOp, rank: u8) -> MirDeviceOutputBinding {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => {
            MirDeviceOutputBinding::ScalarScore {
                output_width: MirDeviceIntWidth::I64,
                has_fallback: false,
            }
        }
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => {
            MirDeviceOutputBinding::ArgPointCoordinates { rank }
        }
    }
}

/// Extended Dials `[4, 3, 2]` (`a ∈ [0, 2, 1, 9]`, `b ∈ [0, 1, 3]`, `c ∈ [0, 2]`):
/// `(a + b + c - 4)^2 + (2a - b + 2c - 1)^2` -> 36 factor cells.
pub(super) fn extended_dials_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: output_binding_for(op, 3),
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
        proven_score_range: MirDeviceIntRange { lo: -300, hi: 800 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -350, hi: 850 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            u_factor(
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
            u_factor(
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
            u_factor(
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
            p_factor(0, 1, 4, 3, 10, -2, -54, 0),
            p_factor(0, 2, 4, 2, 22, 10, 0, 180),
            p_factor(1, 2, 3, 2, 30, -2, -12, 0),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 36,
            padded_total_bytes: 36 * 8,
        },
    }
}

/// Multi-prefix `[12, 4, 3]` plan (144 points) for memory-budget sweep tests.
pub(super) fn multi_prefix_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
    let (e0, e1, e2) = (12u64, 4u64, 3u64);
    let (u0, u1, u2) = (1u64, 1 + e0, 1 + e0 + e1);
    let (p01, p02, p12) = (u2 + e2, u2 + e2 + e0 * e1, u2 + e2 + e0 * e1 + e0 * e2);
    let total_cells = p12 + e1 * e2;
    let a_vals: Vec<i64> = vec![0, 3, 1, 9, 2, 7, 4, 8, 5, 11, 6, 10];
    MirDeviceSpaceFactorPlan {
        op,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: output_binding_for(op, 3),
        ordered_extents: vec![e0, e1, e2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(a_vals),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 2, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -400, hi: 2000 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -500, hi: 2200 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            u_factor(
                0,
                e0,
                u0,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                -200,
                1000,
            ),
            u_factor(
                1,
                e1,
                u1,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                -20,
                40,
            ),
            u_factor(
                2,
                e2,
                u2,
                vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                -30,
                40,
            ),
        ],
        pairs: vec![
            p_factor(0, 1, e0, e1, p01, -2, -80, 20),
            p_factor(0, 2, e0, e2, p02, 10, 0, 300),
            p_factor(1, 2, e1, e2, p12, -2, -20, 10),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: total_cells,
            padded_total_bytes: total_cells * 8,
        },
    }
}

/// Two-row `RowResiduals` plan on `[4, 3, 2]` with runtime `targets: [i64; 2]`.
fn two_row_residuals_source(op: MirDeviceSpaceExtremumOp) -> SpaceOptPrepSource {
    let mut plan = extended_dials_plan(op);
    plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 1,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![2],
        },
    }];

    let mut r0_axes = BTreeMap::new();
    r0_axes.insert(0, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    r0_axes.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    r0_axes.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let r0 = SpaceOptRowResidual {
        weight: None,
        constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
            capture: MirFactorCaptureId(0),
            row_dim: 0,
            coeff: -1,
        }],
        axis_atoms: r0_axes,
    };

    let mut r1_axes = BTreeMap::new();
    r1_axes.insert(0, vec![SpaceOptRowAtom::AxisValue { coeff: 2 }]);
    r1_axes.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: -1 }]);
    r1_axes.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: 2 }]);
    let r1 = SpaceOptRowResidual {
        weight: None,
        constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
            capture: MirFactorCaptureId(0),
            row_dim: 0,
            coeff: -1,
        }],
        axis_atoms: r1_axes,
    };

    SpaceOptPrepSource::RowResiduals {
        plan,
        capture_names: vec!["targets".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![r0, r1],
    }
}

fn host_oracle_with_fn(
    plan: &MirDeviceSpaceFactorPlan,
    eval: impl Fn(i64, i64, i64) -> i64,
) -> (i64, u64, [u64; 3]) {
    let domain_vals = |axis: usize| -> Vec<i64> {
        match &plan.axis_domains[axis] {
            MirDeviceAxisDomain::ExplicitValues(v) => v.clone(),
            MirDeviceAxisDomain::Range { start, step, len } => {
                (0..*len).map(|i| start + (i as i64) * step).collect()
            }
        }
    };
    let av = domain_vals(0);
    let bv = domain_vals(1);
    let cv = domain_vals(2);
    let (e0, e1, e2) = (av.len() as u64, bv.len() as u64, cv.len() as u64);

    let mut best: Option<(i64, u64, [u64; 3])> = None;
    for ia in 0..e0 {
        for ib in 0..e1 {
            for ic in 0..e2 {
                let ord = ia * (e1 * e2) + ib * e2 + ic;
                let score = eval(av[ia as usize], bv[ib as usize], cv[ic as usize]);
                let better = match best {
                    None => true,
                    Some((bs, bo, _)) => match plan.op {
                        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin => {
                            score < bs || (score == bs && ord < bo)
                        }
                        MirDeviceSpaceExtremumOp::Max | MirDeviceSpaceExtremumOp::ArgMax => {
                            score > bs || (score == bs && ord < bo)
                        }
                    },
                };
                if better {
                    best = Some((score, ord, [ia, ib, ic]));
                }
            }
        }
    }
    best.expect("non-empty space")
}

pub(super) fn host_oracle(
    plan: &MirDeviceSpaceFactorPlan,
    targets: [i64; 2],
) -> (i64, u64, [u64; 3]) {
    host_oracle_with_fn(plan, |a, b, c| {
        let r1 = a + b + c - targets[0];
        let r2 = 2 * a - b + 2 * c - targets[1];
        r1 * r1 + r2 * r2
    })
}

fn host_row_residuals_oracle(
    plan: &MirDeviceSpaceFactorPlan,
    targets: [i64; 2],
) -> (i64, u64, [u64; 3]) {
    host_oracle_with_fn(plan, |a, b, c| {
        targets
            .iter()
            .map(|&t| {
                let r1 = a + b + c - t;
                let r2 = 2 * a - b + 2 * c - t;
                r1 * r1 + r2 * r2
            })
            .sum()
    })
}

pub(super) fn decode_i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

pub(super) fn decode_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

pub(super) fn encode_i64s(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(super) fn expected_output_vec(
    op: MirDeviceSpaceExtremumOp,
    arg_coords: ArgCoords,
    oracle: (i64, u64, [u64; 3]),
) -> Vec<i64> {
    match op {
        MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max => vec![oracle.0],
        MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax => match arg_coords {
            ArgCoords::Flat => vec![oracle.1 as i64],
            ArgCoords::RowMajor { .. } => {
                vec![oracle.2[0] as i64, oracle.2[1] as i64, oracle.2[2] as i64]
            }
        },
    }
}

pub(super) fn make_spec(
    name: &str,
    source: SpaceOptPrepSource,
    arg_coords: ArgCoords,
) -> SpaceOptDispatchSpec {
    let mut spec = SpaceOptDispatchSpec::new(name, source, "out", ScalarType::I64);
    spec.arg_coords = arg_coords;
    spec.result_presence_name = Some("present".to_owned());
    spec
}

#[test]
fn space_opt_6_7_cpu_kir_bounded_and_dense_match_host_and_refresh_on_changed_inputs() {
    let clif = Target::cranelift();
    let ops = [
        (MirDeviceSpaceExtremumOp::Min, ArgCoords::Flat),
        (MirDeviceSpaceExtremumOp::Max, ArgCoords::Flat),
        (MirDeviceSpaceExtremumOp::ArgMin, ArgCoords::Flat),
        (
            MirDeviceSpaceExtremumOp::ArgMin,
            ArgCoords::RowMajor { rank: 3 },
        ),
        (MirDeviceSpaceExtremumOp::ArgMax, ArgCoords::Flat),
        (
            MirDeviceSpaceExtremumOp::ArgMax,
            ArgCoords::RowMajor { rank: 3 },
        ),
    ];

    for (op, arg_coords) in ops {
        let plan = extended_dials_plan(op);
        let oracle = host_oracle(&plan, [4, 1]);
        let expected = expected_output_vec(op, arg_coords, oracle);
        let out_cells = expected.len();
        let spec = make_spec(
            "dials_ext",
            SpaceOptPrepSource::FromMirPlan {
                plan: plan.clone(),
                capture_names: Vec::new(),
            },
            arg_coords,
        );

        for pref in [
            SpaceOptDeviceRoutePreference::Auto,
            SpaceOptDeviceRoutePreference::ForceDense,
        ] {
            let mut budget = SpaceOptDeviceBudgetConfig::default();
            budget.route_preference = pref;
            budget.enable_work_counters = true;
            let route = plan_device_space_opt_route(&spec, &clif, &budget).expect("route");
            let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("bundle");
            let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");

            let mut out_buf = vec![0u8; out_cells * 8];
            let mut pres_buf = vec![0u8; 4];
            let receipt = exec
                .invoke(
                    &SpaceOptInvokeInputs::default(),
                    &mut out_buf,
                    &mut pres_buf,
                )
                .expect("invoke");
            assert!(receipt.succeeded);
            assert_eq!(decode_u32(&pres_buf), 1);
            assert_eq!(decode_i64s(&out_buf), expected);
            assert!(receipt.peak_scratch_bytes <= receipt.budget_bytes);
            assert_eq!(receipt.sync_count, 1);
            assert!(receipt.readback_count <= 2);

            if pref == SpaceOptDeviceRoutePreference::Auto {
                assert_eq!(receipt.route, SpaceOptExecutedRouteKind::BoundedTiled);
                if matches!(
                    op,
                    MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin
                ) {
                    let active = receipt.active_prefixes.expect("active counter");
                    let skipped = receipt.skipped_prefixes.expect("skipped counter");
                    assert!(skipped >= 1, "a=9 must be pruned for {op:?}");
                    assert_eq!(receipt.scored_members, Some(18));
                    assert_eq!(active + skipped, 3);
                }
            } else {
                assert_eq!(receipt.route, SpaceOptExecutedRouteKind::DenseFactored);
            }
        }
    }

    // Two-row RowResiduals with changed runtime target data on the SAME compiled program.
    for (op, arg_coords) in ops {
        let source = two_row_residuals_source(op);
        let plan = source.plan().clone();
        let spec = make_spec("row_res_reuse", source, arg_coords);
        let mut budget = SpaceOptDeviceBudgetConfig::default();
        budget.enable_work_counters = true;
        let route = plan_device_space_opt_route(&spec, &clif, &budget).expect("route");
        let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("bundle");
        let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");

        let t1 = [4i64, 1i64];
        let t1_bytes = encode_i64s(&t1);
        let mut out_buf = vec![
            0u8;
            if matches!(arg_coords, ArgCoords::RowMajor { .. }) {
                24
            } else {
                8
            }
        ];
        let mut pres_buf = vec![0u8; 4];
        let r1 = exec
            .invoke(
                &SpaceOptInvokeInputs::default().with_buffer("targets", &t1_bytes),
                &mut out_buf,
                &mut pres_buf,
            )
            .expect("invoke t1");
        assert_eq!(decode_u32(&pres_buf), 1);
        assert_eq!(
            decode_i64s(&out_buf),
            expected_output_vec(op, arg_coords, host_row_residuals_oracle(&plan, t1))
        );
        assert_eq!(r1.sync_count, 1);
        assert_eq!(r1.readback_count, 2);

        // Reuse the SAME compiled executor with shifted targets moving optimum to a=9!
        let t2 = [14i64, 18i64];
        let t2_bytes = encode_i64s(&t2);
        let r2 = exec
            .invoke(
                &SpaceOptInvokeInputs::default().with_buffer("targets", &t2_bytes),
                &mut out_buf,
                &mut pres_buf,
            )
            .expect("invoke t2");
        assert_eq!(decode_u32(&pres_buf), 1);
        assert_eq!(
            decode_i64s(&out_buf),
            expected_output_vec(op, arg_coords, host_row_residuals_oracle(&plan, t2))
        );
        assert_eq!(r2.sync_count, 1);
        assert_eq!(r2.readback_count, 2);
        let act1 = r1.active_prefixes.expect("act1");
        let skp1 = r1.skipped_prefixes.expect("skp1");
        let act2 = r2.active_prefixes.expect("act2");
        let skp2 = r2.skipped_prefixes.expect("skp2");
        assert_eq!(act1 + skp1, 3);
        assert_eq!(act2 + skp2, 3);
        if matches!(
            op,
            MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::ArgMin
        ) {
            assert_ne!(skp1, skp2, "pruning count must refresh on changed targets");
        }
    }
}

#[test]
fn space_opt_6_7_budget_sweep_shrinks_tile_size_then_dense_then_ordinary() {
    let clif = Target::cranelift();
    let metal = Target::metal();
    let plan = multi_prefix_plan(MirDeviceSpaceExtremumOp::ArgMin);
    let expected = expected_output_vec(
        MirDeviceSpaceExtremumOp::ArgMin,
        ArgCoords::Flat,
        host_oracle(&plan, [4, 1]),
    );
    let spec = make_spec(
        "sweep",
        SpaceOptPrepSource::FromMirPlan {
            plan: plan.clone(),
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );

    // 1. Large budget -> BoundedTiled with largest tile_len (11).
    let large_budget = SpaceOptDeviceBudgetConfig::default();
    let large_route = plan_device_space_opt_route(&spec, &clif, &large_budget).expect("large");
    let SpaceOptDeviceRoute::BoundedTiled(large_plan) = &large_route else {
        panic!("expected BoundedTiled on large budget, got {large_route:?}");
    };
    assert_eq!(large_plan.tile_len, 11);
    assert!(large_plan.peak_scratch_bytes <= large_budget.max_scratch_bytes);

    // 2. Tighter budget -> BoundedTiled with strictly smaller tile_len.
    let tight_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: large_plan.peak_scratch_bytes - 48,
        ..Default::default()
    };
    let tight_route = plan_device_space_opt_route(&spec, &clif, &tight_budget).expect("tight");
    let SpaceOptDeviceRoute::BoundedTiled(tight_plan) = &tight_route else {
        panic!("expected BoundedTiled on tight budget, got {tight_route:?}");
    };
    assert!(tight_plan.tile_len < large_plan.tile_len);
    assert!(tight_plan.num_bounded_tiles >= 2);
    assert!(tight_plan.peak_scratch_bytes <= tight_budget.max_scratch_bytes);

    // 3. Below bounded minimum -> DenseFactored.
    let min_bounded_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: tight_plan.peak_scratch_bytes,
        max_tile_len_cap: 1,
        ..Default::default()
    };
    let min_bounded_route =
        plan_device_space_opt_route(&spec, &clif, &min_bounded_budget).expect("min bounded");
    let SpaceOptDeviceRoute::BoundedTiled(min_bounded_plan) = &min_bounded_route else {
        panic!("expected BoundedTiled(tile_len=1), got {min_bounded_route:?}");
    };
    assert_eq!(min_bounded_plan.tile_len, 1);

    let dense_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: min_bounded_plan.peak_scratch_bytes - 1,
        ..Default::default()
    };
    let dense_route = plan_device_space_opt_route(&spec, &clif, &dense_budget).expect("dense");
    let SpaceOptDeviceRoute::DenseFactored(dense_plan) = &dense_route else {
        panic!("expected DenseFactored, got {dense_route:?}");
    };
    assert!(dense_plan.peak_scratch_bytes <= dense_budget.max_scratch_bytes);

    // Execute all three admitted routes and assert identical winner.
    for (route, budget) in [
        (large_route, large_budget),
        (tight_route, tight_budget),
        (dense_route.clone(), dense_budget),
    ] {
        let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("bundle");
        let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");
        let mut out_buf = vec![0u8; 8];
        let mut pres_buf = vec![0u8; 4];
        let receipt = exec
            .invoke(
                &SpaceOptInvokeInputs::default(),
                &mut out_buf,
                &mut pres_buf,
            )
            .expect("invoke");
        assert_eq!(decode_u32(&pres_buf), 1);
        assert_eq!(decode_i64s(&out_buf), expected);
        assert!(receipt.peak_scratch_bytes <= receipt.budget_bytes);
    }

    // 4. Below dense minimum -> OrdinaryDevice (never silent CPU scoring).
    let ordinary_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: dense_plan.peak_scratch_bytes - 1,
        ..Default::default()
    };
    let ordinary_route =
        plan_device_space_opt_route(&spec, &clif, &ordinary_budget).expect("ordinary");
    assert!(
        matches!(ordinary_route, SpaceOptDeviceRoute::OrdinaryDevice { .. }),
        "expected OrdinaryDevice, got {ordinary_route:?}"
    );

    // 5. Metal target planning & validation (both single-program BoundedTiled and DenseFactored).
    let metal_budget = SpaceOptDeviceBudgetConfig::default();
    let metal_route =
        plan_device_space_opt_route(&spec, &metal, &metal_budget).expect("metal route");
    let SpaceOptDeviceRoute::BoundedTiled(metal_plan) = &metal_route else {
        panic!("expected Metal BoundedTiled, got {metal_route:?}");
    };
    let metal_single = build_bounded_single_program(&spec, metal_plan, &metal, &metal_budget)
        .expect("metal single");
    radix_kir::validate(&metal_single, &metal).expect("metal single validate");
    radix_kir::legalize(&metal_single, &metal).expect("metal single legalize");

    let mut metal_dense_budget = metal_budget.clone();
    metal_dense_budget.route_preference = SpaceOptDeviceRoutePreference::ForceDense;
    let metal_dense_route =
        plan_device_space_opt_route(&spec, &metal, &metal_dense_budget).expect("metal dense");
    assert!(matches!(
        metal_dense_route,
        SpaceOptDeviceRoute::DenseFactored(_)
    ));
    let _ = build_staged_bundle(&spec, &metal_dense_route, &metal_dense_budget, &metal)
        .expect("metal dense bundle");
}

#[test]
fn space_opt_6_7_fault_cleanup_resource_guards_and_recovery() {
    let clif = Target::cranelift();
    let source = two_row_residuals_source(MirDeviceSpaceExtremumOp::Min);
    let plan = source.plan().clone();
    let spec = make_spec("fault_recov", source, ArgCoords::Flat);
    let mut budget = SpaceOptDeviceBudgetConfig::default();
    budget.enable_work_counters = true;
    let route = plan_device_space_opt_route(&spec, &clif, &budget).expect("route");
    let bundle = build_staged_bundle(&spec, &route, &budget, &clif).expect("bundle");
    let mut exec = CompiledCpuKirSpaceOpt::compile(bundle, &clif).expect("compile");

    // 1. Valid call.
    let mut out_buf = vec![0u8; 8];
    let mut pres_buf = vec![0u8; 4];
    let ok1 = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[4, 1])),
            &mut out_buf,
            &mut pres_buf,
        )
        .expect("valid call 1");
    assert_eq!(decode_u32(&pres_buf), 1);
    assert_eq!(
        decode_i64s(&out_buf),
        vec![host_row_residuals_oracle(&plan, [4, 1]).0]
    );
    assert!(ok1.succeeded);

    // 2. Overflowing call faults cleanly, clears presence_buf, and invalidates stale output.
    let ovf_targets = encode_i64s(&[i64::MAX / 2, i64::MAX / 2]);
    let fault_err = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &ovf_targets),
            &mut out_buf,
            &mut pres_buf,
        )
        .expect_err("overflow must fault");
    assert!(matches!(
        fault_err,
        SpaceOptDispatchError::KernelFault { .. }
    ));
    assert_eq!(decode_u32(&pres_buf), 0, "presence must be invalidated");
    assert_eq!(decode_i64s(&out_buf), vec![0], "stale output invalidated");

    // 3. Recovery call on the SAME loaded executor succeeds with clean reset counters.
    let ok2 = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[14, 18])),
            &mut out_buf,
            &mut pres_buf,
        )
        .expect("recovery call");
    assert_eq!(decode_u32(&pres_buf), 1);
    assert_eq!(
        decode_i64s(&out_buf),
        vec![host_row_residuals_oracle(&plan, [14, 18]).0]
    );
    assert_eq!(
        ok2.active_prefixes.expect("active") + ok2.skipped_prefixes.expect("skipped"),
        3
    );

    // 4. Pre-dispatch resource guards fail with dispatch_count == 0.
    let mut short_out = vec![0u8; 4];
    let guard_out = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[4, 1])),
            &mut short_out,
            &mut pres_buf,
        )
        .expect_err("undersized output");
    match guard_out {
        SpaceOptDispatchError::ResourceGuard { receipt, .. } => {
            assert_eq!(receipt.dispatch_count, 0);
        }
        other => panic!("expected ResourceGuard, got {other:?}"),
    }

    let mut short_pres = vec![0u8; 2];
    let guard_pres = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[4, 1])),
            &mut out_buf,
            &mut short_pres,
        )
        .expect_err("undersized presence");
    match guard_pres {
        SpaceOptDispatchError::ResourceGuard { receipt, .. } => {
            assert_eq!(receipt.dispatch_count, 0);
        }
        other => panic!("expected ResourceGuard, got {other:?}"),
    }

    let guard_cap = exec
        .invoke(
            &SpaceOptInvokeInputs::default().with_buffer("targets", &encode_i64s(&[4])),
            &mut out_buf,
            &mut pres_buf,
        )
        .expect_err("undersized capture buffer");
    match guard_cap {
        SpaceOptDispatchError::ResourceGuard { receipt, .. } => {
            assert_eq!(receipt.dispatch_count, 0);
        }
        other => panic!("expected ResourceGuard, got {other:?}"),
    }

    // 5. Missing Feature::Int64 (WGSL) and invalid device_max_bits fail closed.
    let wgsl = Target::wgsl();
    let wgsl_err = plan_device_space_opt_route(&spec, &wgsl, &budget).expect_err("wgsl rejected");
    assert!(matches!(
        wgsl_err,
        SpaceOptDispatchError::UnsupportedTarget(_)
    ));

    let mut bad_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::Min);
    bad_plan.device_max_bits = 16;
    let bad_spec = make_spec(
        "bad_bits",
        SpaceOptPrepSource::FromMirPlan {
            plan: bad_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    let bad_err = plan_device_space_opt_route(&bad_spec, &clif, &budget).expect_err("bad bits");
    assert!(matches!(bad_err, SpaceOptDispatchError::InvalidPlan(_)));
}

fn cpu_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 1,
        unified_memory: false,
    }
}

#[test]
fn space_opt_6_7_kir_grid_compiled_source_admits_staged_plan_and_falls_back_by_budget() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/space_opt_6_7/device_space_extrema.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);

    crate::test_support::with_lowered_package_mir(&config, &fixture, |lowered| {
        let (program, _, _, emissions) = super::super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");

        let emissions: BTreeMap<String, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();

        let entry_name = |func_id| {
            let func = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == func_id)
                .expect("kernel MIR function");
            radix_mir::kernel_entry_name(func, &lowered.interner)
        };

        let has_prep_stage = |units: &super::super::KirRowUnits, kernel_name: &str| {
            units
                .units
                .values()
                .find(|printed| entry_name(printed.function) == kernel_name)
                .expect("kernel present in KirRowUnits")
                .classes[0]
                .0
                .stages
                .iter()
                .any(|s| s.entry.ends_with("_prep") || s.entry.ends_with(".prep"))
        };

        // 1. Default budget: admits staged space-opt plan for dials_min & dials_argmin;
        // keeps dials_cubic_min on ordinary grid_reduce.
        let mut default_sink = super::super::ModuleSink::cpu(Vec::new());
        let default_units = super::super::kir_grid_units_with_space_opt_budget(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Cpu, cpu_caps()),
            None,
            &mut default_sink,
            &SpaceOptDeviceBudgetConfig::default(),
        )
        .expect("default kir_grid_units");
        assert!(
            default_units.refused.is_empty(),
            "{:?}",
            default_units.refused
        );
        assert!(
            default_units.not_yet.is_empty(),
            "{:?}",
            default_units.not_yet
        );
        assert!(has_prep_stage(&default_units, "dials_min"));
        assert!(has_prep_stage(&default_units, "dials_argmin"));
        assert!(!has_prep_stage(&default_units, "dials_cubic_min"));

        // 2. Tiny budget (16 bytes): cleanly selects ordinary device grid_reduce for all three!
        let tiny_budget = SpaceOptDeviceBudgetConfig {
            max_scratch_bytes: 16,
            ..Default::default()
        };
        let mut tiny_sink = super::super::ModuleSink::cpu(Vec::new());
        let tiny_units = super::super::kir_grid_units_with_space_opt_budget(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Cpu, cpu_caps()),
            None,
            &mut tiny_sink,
            &tiny_budget,
        )
        .expect("tiny kir_grid_units");
        assert!(tiny_units.refused.is_empty(), "{:?}", tiny_units.refused);
        assert!(tiny_units.not_yet.is_empty(), "{:?}", tiny_units.not_yet);
        assert!(!has_prep_stage(&tiny_units, "dials_min"));
        assert!(!has_prep_stage(&tiny_units, "dials_argmin"));
        assert!(!has_prep_stage(&tiny_units, "dials_cubic_min"));
    })
    .expect("package lowers cleanly");
}
