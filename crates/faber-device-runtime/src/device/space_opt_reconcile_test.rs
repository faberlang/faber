//! Companion tests for space-optimization reconciliation and work audit (`#3108`).
//! Zero embedded Faber source strings or temporary `.fab` files.

use super::audit::{
    SpaceOptAuditError, reconcile_disjoint_ranges, reconcile_small_domain_coverage,
};
use super::harness::{
    SpaceOptBackendMatrixRow, SpaceOptReconcileConfig, SpaceOptReconcileError,
    reconcile_cpu_kir_routes, reconcile_cpu_kir_routes_with_config,
};
use super::matrix::decode_device_winner;
use super::{
    SpaceOptCoverageKind, SpaceOptExecutionRoute, SpaceOptExecutionTier, SpaceOptRunReconciliation,
};
use crate::device::space_opt_dispatch::alloc_program_scratches;
use crate::device::space_opt_dispatch::plan::{
    SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptDeviceRoutePreference,
    plan_device_space_opt_route,
};
use crate::device::space_opt_dispatch::program::{
    build_bounded_single_program, build_staged_bundle,
};
use crate::device::space_opt_dispatch::{
    SpaceOptDispatchError, SpaceOptDispatchSpec, SpaceOptInvokeInputs,
};
use radix_kir::build::ProgramBuilder;
use radix_kir::build::expr::{lit_u64, lt, ne, or};
use radix_kir::{Expr, KernelTier, ScalarType, ScratchInit, Size, Target, Type};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_dense::SpaceOptDenseMembership;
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

fn slice(offset_cells: u64, len_cells: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * 8,
        len_bytes: len_cells * 8,
    }
}

fn u_factor(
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

fn p_factor(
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

fn extended_dials_plan(op: MirDeviceSpaceExtremumOp) -> MirDeviceSpaceFactorPlan {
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

fn make_spec(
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
fn space_opt_7_2_extended_dials_a9_full_and_one_hole_reconcile_exact_coverage() {
    let budget = SpaceOptDeviceBudgetConfig::default();

    // 1. Full membership: domain_capacity = 24, known_valid_count = 24, static_holes = 0.
    //    Bounded run prunes only a = 9 (6 points), leaving 18 uniquely scored + 6 excluded == 24.
    let full_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin);
    let full_spec = make_spec(
        "dials_ext_full",
        SpaceOptPrepSource::FromMirPlan {
            plan: full_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    let full_report = reconcile_cpu_kir_routes(
        &full_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_: u64| true),
        true,
    )
    .expect("full membership reconciliation succeeds");

    let b = &full_report.bounded_device;
    assert_eq!(b.measured.domain_capacity, 24);
    assert_eq!(b.measured.known_valid_count, Some(24));
    assert_eq!(b.measured.static_holes, Some(0));
    assert_eq!(b.measured.uniquely_scored_points, Some(18));
    assert_eq!(b.measured.certified_exclusions, Some(6));
    assert_eq!(
        b.measured
            .uniquely_scored_points
            .zip(b.measured.certified_exclusions)
            .map(|(s, e)| s + e),
        Some(24)
    );
    assert_eq!(b.measured.seed_or_pilot_probes, 1);
    assert_eq!(b.measured.refinement_replays, 0);
    assert_eq!(b.measured.eliminated_prefixes, Some(1));
    assert_eq!(b.measured.admitted_prefixes, Some(3));
    assert_eq!(b.measured.prefix_decisions, Some(4));
    assert_eq!(b.winner_score, Some(1));
    assert_eq!(b.winner_ordinal, Some(5));
    match &b.coverage {
        SpaceOptCoverageKind::ExactSmallDomain(sum) => {
            assert_eq!(sum.domain_capacity, 24);
            assert_eq!(sum.known_valid_count, 24);
            assert_eq!(sum.static_holes, 0);
            assert_eq!(sum.uniquely_scored_points, 18);
            assert_eq!(sum.certified_exclusions, 6);
            assert_eq!(sum.seed_or_pilot_probes, 1);
            assert_eq!(sum.refinement_replays, 0);
        }
        other => panic!("expected ExactSmallDomain coverage, got {other:?}"),
    }

    // Also verify DenseDevice and DirectHost both cover all 24 legal points cleanly.
    assert_eq!(
        full_report.direct_host.measured.uniquely_scored_points,
        Some(24)
    );
    assert_eq!(
        full_report.dense_device.measured.uniquely_scored_points,
        Some(24)
    );
    assert_eq!(
        full_report.dense_device.measured.certified_exclusions,
        Some(0)
    );

    // 2. Remove one legal point at coordinate (1, 0, 0) (ord = 6, in prefix a=2):
    //    domain_capacity = 24, static_holes = 1, known_valid_count = 23 -> 17 scored + 6 excluded == 23.
    let mut hole_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin);
    hole_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let c0 = radix_kir::ir::VarId(0);
    let c1 = radix_kir::ir::VarId(1);
    let c2 = radix_kir::ir::VarId(2);
    let not_hole_1_0_0 = or(
        ne(Expr::Var(c0), lit_u64(1)),
        or(ne(Expr::Var(c1), lit_u64(0)), ne(Expr::Var(c2), lit_u64(0))),
    );
    let mut hole_spec = make_spec(
        "dials_ext_one_hole",
        SpaceOptPrepSource::FromMirPlan {
            plan: hole_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    hole_spec.allow_masked_dense_table_reads = true;
    hole_spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        value: not_hole_1_0_0,
        captures: Vec::new(),
    });

    let hole_report = reconcile_cpu_kir_routes(
        &hole_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|ord: u64| ord != 6),
        true,
    )
    .expect("one-hole membership reconciliation succeeds");

    let hb = &hole_report.bounded_device;
    assert_eq!(hb.measured.domain_capacity, 24);
    assert_eq!(hb.measured.static_holes, Some(1));
    assert_eq!(hb.measured.known_valid_count, Some(23));
    assert_eq!(hb.measured.uniquely_scored_points, Some(17));
    assert_eq!(hb.measured.certified_exclusions, Some(6));
    assert_eq!(
        hb.measured
            .uniquely_scored_points
            .zip(hb.measured.certified_exclusions)
            .map(|(s, e)| s + e),
        Some(23)
    );
    assert_eq!(
        hole_report.dense_device.measured.uniquely_scored_points,
        Some(23)
    );
    assert_eq!(
        hole_report.direct_host.measured.uniquely_scored_points,
        Some(23)
    );
    assert_eq!(hb.winner_score, Some(1));
    assert_eq!(hb.winner_ordinal, Some(5));
}

#[test]
fn space_opt_7_2_duplicate_and_missing_positions_fail_even_when_totals_cancel() {
    // Inject duplicate ord = 5 AND omit legal ord = 7 so scored.len() + excluded.len() == 24!
    let mut scored_canceling: Vec<u64> = (0..18).filter(|&o| o != 7).collect();
    scored_canceling.push(5);
    let excluded_a9: Vec<u64> = (18..24).collect();
    assert_eq!(scored_canceling.len() + excluded_a9.len(), 24);

    let cancel_err =
        reconcile_small_domain_coverage(24, |_| true, &scored_canceling, &excluded_a9, 1, 0)
            .expect_err("duplicate + missing canceling in total must fail");
    assert_eq!(
        cancel_err,
        SpaceOptAuditError::DuplicateAndMissingDetected {
            duplicates: vec![5],
            missing: vec![7],
        }
    );

    // Same canceling check on excluded_positions: duplicate ord = 19 AND omit ord = 20.
    let scored_18: Vec<u64> = (0..18).collect();
    let excluded_canceling = vec![18, 19, 19, 21, 22, 23];
    assert_eq!(scored_18.len() + excluded_canceling.len(), 24);
    let excl_cancel_err =
        reconcile_small_domain_coverage(24, |_| true, &scored_18, &excluded_canceling, 1, 0)
            .expect_err("duplicate + missing in excluded_positions must fail");
    assert_eq!(
        excl_cancel_err,
        SpaceOptAuditError::DuplicateAndMissingDetected {
            duplicates: vec![19],
            missing: vec![20],
        }
    );

    // Static hole counted as scored fails; static hole counted as excluded fails.
    let valid_scored: Vec<u64> = (0..18).filter(|&o| o != 6).collect();
    let mut hole_in_scored = valid_scored.clone();
    hole_in_scored.push(6);
    let hole_scored_err =
        reconcile_small_domain_coverage(24, |ord| ord != 6, &hole_in_scored, &excluded_a9, 1, 0)
            .expect_err("static hole counted as scored must fail");
    assert_eq!(
        hole_scored_err,
        SpaceOptAuditError::HoleOverlapWithScored { ordinal: 6 }
    );

    let mut hole_in_excluded = excluded_a9.clone();
    hole_in_excluded.push(6);
    let hole_excl_err =
        reconcile_small_domain_coverage(24, |ord| ord != 6, &valid_scored, &hole_in_excluded, 1, 0)
            .expect_err("static hole counted as excluded must fail");
    assert_eq!(
        hole_excl_err,
        SpaceOptAuditError::HoleOverlapWithExcluded { ordinal: 6 }
    );

    // Overlap between scored and excluded fails.
    let mut overlap_excluded = excluded_a9.clone();
    overlap_excluded.push(3);
    let overlap_err = reconcile_small_domain_coverage(
        24,
        |_| true,
        &(0..18).collect::<Vec<_>>(),
        &overlap_excluded,
        0,
        0,
    )
    .expect_err("overlap between scored and excluded must fail");
    assert_eq!(
        overlap_err,
        SpaceOptAuditError::ScoredAndExcludedOverlap { ordinal: 3 }
    );

    // Out-of-range ordinal fails.
    let oob_err = reconcile_small_domain_coverage(24, |_| true, &[24], &[], 0, 0)
        .expect_err("out-of-range ordinal must fail");
    assert_eq!(
        oob_err,
        SpaceOptAuditError::UnexpectedOutOfRangePosition {
            ordinal: 24,
            capacity: 24,
        }
    );

    // Probes and refinement replays NEVER inflate uniquely_scored_points.
    let probe_summary =
        reconcile_small_domain_coverage(24, |ord| ord != 6, &valid_scored, &excluded_a9, 5, 3)
            .expect("valid coverage with probes and replays passes");
    assert_eq!(probe_summary.uniquely_scored_points, 17);
    assert_eq!(probe_summary.certified_exclusions, 6);
    assert_eq!(probe_summary.static_holes, 1);
    assert_eq!(probe_summary.seed_or_pilot_probes, 5);
    assert_eq!(probe_summary.refinement_replays, 3);

    // Large-domain disjoint range partition (1,000,000 points, zero full-grid allocation).
    let large = reconcile_disjoint_ranges(
        1_000_000,
        &[(0, 250_000), (600_000, 900_000)],
        &[(250_000, 550_000), (900_000, 1_000_000)],
        &[(550_000, 600_000)],
    )
    .expect("disjoint partition of 1_000_000 points passes");
    assert_eq!(large.domain_capacity, 1_000_000);
    assert_eq!(large.uniquely_scored_points, 550_000);
    assert_eq!(large.certified_exclusions, 400_000);
    assert_eq!(large.static_holes, 50_000);
    assert_eq!(large.known_valid_count, 950_000);

    // Overlapping ranges fail.
    let overlap_range_err =
        reconcile_disjoint_ranges(1_000_000, &[(0, 500_001)], &[(500_000, 1_000_000)], &[])
            .expect_err("overlapping ranges must fail");
    assert!(matches!(
        overlap_range_err,
        SpaceOptAuditError::OverlappingRanges { .. }
    ));

    // Gapped ranges fail.
    let gapped_range_err =
        reconcile_disjoint_ranges(1_000_000, &[(0, 400_000)], &[(500_000, 1_000_000)], &[])
            .expect_err("gapped ranges must fail");
    assert_eq!(
        gapped_range_err,
        SpaceOptAuditError::CountMismatch {
            expected: 1_000_000,
            actual: 900_000,
        }
    );

    // Masked domain without legal_membership_fn fails closed; with legal_membership_fn and
    // small_domain_audit_limit < capacity, reports Unavailable with certified_exclusions == None.
    let mut masked_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::Min);
    masked_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let c0 = radix_kir::ir::VarId(0);
    let c1 = radix_kir::ir::VarId(1);
    let c2 = radix_kir::ir::VarId(2);
    let mut masked_spec = make_spec(
        "dials_masked_unavail",
        SpaceOptPrepSource::FromMirPlan {
            plan: masked_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    masked_spec.allow_masked_dense_table_reads = true;
    masked_spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        // Actually masks coordinate index 3 (a = 9, ordinals 18..24) -> 18 legal, 6 holes.
        value: ne(Expr::Var(c0), lit_u64(3)),
        captures: Vec::new(),
    });
    let no_oracle: Option<fn(u64) -> bool> = None;
    let missing_oracle_err = reconcile_cpu_kir_routes(
        &masked_spec,
        &SpaceOptInvokeInputs::default(),
        &SpaceOptDeviceBudgetConfig::default(),
        no_oracle,
        false,
    )
    .expect_err("masked domain without legal_membership_fn must fail closed");
    assert!(matches!(
        missing_oracle_err,
        SpaceOptReconcileError::InvalidSpec(_)
    ));

    let tight_limit_cfg = SpaceOptReconcileConfig {
        small_domain_audit_limit: 12,
        include_uninstrumented_control: false,
    };
    let masked_report = reconcile_cpu_kir_routes_with_config(
        &masked_spec,
        &SpaceOptInvokeInputs::default(),
        &SpaceOptDeviceBudgetConfig::default(),
        Some(|ord: u64| ord < 18),
        &tight_limit_cfg,
    )
    .expect("large masked run with oracle completes cleanly with Unavailable exclusions");
    assert!(matches!(
        masked_report.bounded_device.coverage,
        SpaceOptCoverageKind::Unavailable { .. }
    ));
    assert_eq!(
        masked_report.bounded_device.measured.known_valid_count,
        None
    );
    assert_eq!(masked_report.bounded_device.measured.static_holes, None);
    assert_eq!(
        masked_report.bounded_device.measured.uniquely_scored_points,
        Some(18)
    );
    assert_eq!(
        masked_report.bounded_device.measured.certified_exclusions,
        None
    );
    assert_eq!(
        masked_report.dense_device.measured.uniquely_scored_points,
        None
    );
    assert_eq!(
        masked_report.dense_device.measured.certified_exclusions,
        None
    );
    let dense_unavail_row = SpaceOptBackendMatrixRow::from_reconciliation(
        "dials_masked_unavail",
        &masked_report.dense_device,
    );
    assert_eq!(dense_unavail_row.uniquely_scored_points, None);
    assert_eq!(dense_unavail_row.certified_exclusions, None);
}

#[test]
fn space_opt_7_2_direct_dense_bounded_cpu_kir_timings_tiers_and_zero_ordinary_overhead() {
    let budget = SpaceOptDeviceBudgetConfig::default();

    // 1. Extended Dials [4, 3, 2] across DirectHost, DenseDevice, BoundedDevice, and uninstrumented control.
    let dials_spec = make_spec(
        "dials_reconcile",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let dials_rep = reconcile_cpu_kir_routes(
        &dials_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_: u64| true),
        true,
    )
    .expect("extended dials reconciliation");

    // 2. Two-row RowResiduals across all 3 routes + uninstrumented control.
    let rr_source = two_row_residuals_source(MirDeviceSpaceExtremumOp::ArgMin);
    let rr_spec = make_spec("row_residuals_reconcile", rr_source, ArgCoords::Flat);
    let targets: Vec<u8> = [14i64, 18i64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let rr_inputs = SpaceOptInvokeInputs::default().with_buffer("targets", &targets);
    let rr_rep = reconcile_cpu_kir_routes(&rr_spec, &rr_inputs, &budget, Some(|_: u64| true), true)
        .expect("two-row RowResiduals reconciliation");

    for rep in [&dials_rep, &rr_rep] {
        // Exact winner parity across DirectHost, DenseDevice, BoundedDevice.
        assert!(rep.direct_host.winner_valid);
        assert_eq!(rep.direct_host.winner_score, rep.dense_device.winner_score);
        assert_eq!(
            rep.direct_host.winner_score,
            rep.bounded_device.winner_score
        );
        assert_eq!(
            rep.direct_host.winner_ordinal,
            rep.dense_device.winner_ordinal
        );
        assert_eq!(
            rep.direct_host.winner_ordinal,
            rep.bounded_device.winner_ordinal
        );

        // Measured vs estimated fields strictly separated & bounded.
        for rec in [&rep.direct_host, &rep.dense_device, &rep.bounded_device] {
            assert!(
                rec.measured.peak_scratch_bytes <= rec.estimated.estimated_peak_scratch_bytes,
                "measured {} > estimated {}",
                rec.measured.peak_scratch_bytes,
                rec.estimated.estimated_peak_scratch_bytes
            );
            assert!(
                rec.estimated.estimated_peak_scratch_bytes <= rec.estimated.budget_bytes,
                "estimated {} > budget {}",
                rec.estimated.estimated_peak_scratch_bytes,
                rec.estimated.budget_bytes
            );
        }
        assert_eq!(rep.direct_host.measured.preparation_cells, 0);
        assert!(rep.dense_device.measured.preparation_cells > 0);
        assert!(
            rep.bounded_device.measured.preparation_cells
                >= rep.dense_device.measured.preparation_cells
        );
        assert_eq!(rep.direct_host.estimated.split_depth, None);
        assert_eq!(rep.dense_device.estimated.split_depth, None);
        assert!(rep.bounded_device.estimated.split_depth.is_some());
        assert!(rep.bounded_device.estimated.tile_len.is_some());

        // Separate stage timings recorded.
        let timings = rep.bounded_device.timings;
        assert!(timings.prep_ns > 0 || timings.synchronized_search_ns > 0);
        assert_eq!(timings.replay_ns, 0);

        // Uninstrumented control: zero counter bytes, zero full-grid log, sync==1, readback==1,
        // and all unmeasured counter fields stay None (never placeholder Some(0)).
        let uninst = rep
            .uninstrumented_bounded
            .as_ref()
            .expect("uninstrumented control present");
        assert!(uninst.counter_bytes_overhead > 0);
        assert_eq!(uninst.full_grid_log_bytes, 0);
        assert_eq!(uninst.reconciliation.sync_count, 1);
        assert_eq!(uninst.reconciliation.readback_count, 1);
        assert!(!uninst.reconciliation.instrumentation_enabled);
        assert_eq!(uninst.reconciliation.measured.prefix_decisions, None);
        assert_eq!(uninst.reconciliation.measured.admitted_prefixes, None);
        assert_eq!(uninst.reconciliation.measured.eliminated_prefixes, None);
        assert_eq!(uninst.reconciliation.measured.uniquely_scored_points, None);
        assert_eq!(uninst.reconciliation.measured.certified_exclusions, None);
        let uninst_row =
            SpaceOptBackendMatrixRow::from_reconciliation("uninstrumented", &uninst.reconciliation);
        assert_eq!(uninst_row.uniquely_scored_points, None);
        assert_eq!(uninst_row.certified_exclusions, None);
        assert_eq!(
            uninst.reconciliation.winner_score,
            rep.direct_host.winner_score
        );
        assert_eq!(
            uninst.reconciliation.winner_ordinal,
            rep.direct_host.winner_ordinal
        );
    }

    // Verify all-masked empty domain with spec.fallback = Some(-999) parity across all 3 routes.
    let mut empty_plan = extended_dials_plan(MirDeviceSpaceExtremumOp::Min);
    empty_plan.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I64,
        has_fallback: true,
    };
    empty_plan.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    let c0 = radix_kir::ir::VarId(0);
    let c1 = radix_kir::ir::VarId(1);
    let c2 = radix_kir::ir::VarId(2);
    let mut empty_spec = make_spec(
        "dials_all_masked_fallback",
        SpaceOptPrepSource::FromMirPlan {
            plan: empty_plan,
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    empty_spec.allow_masked_dense_table_reads = true;
    empty_spec.fallback = Some(-999);
    empty_spec.membership = Some(SpaceOptDenseMembership {
        coords: vec![c0, c1, c2],
        block: Vec::new(),
        value: lt(Expr::Var(c0), lit_u64(0)),
        captures: Vec::new(),
    });
    let empty_rep = reconcile_cpu_kir_routes(
        &empty_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_: u64| false),
        true,
    )
    .expect("all-masked empty domain with fallback reconciles cleanly");
    for rec in [
        &empty_rep.direct_host,
        &empty_rep.dense_device,
        &empty_rep.bounded_device,
    ] {
        assert!(!rec.winner_valid);
        assert_eq!(rec.winner_score, Some(-999));
        assert_eq!(rec.winner_ordinal, None);
    }
    assert_eq!(
        empty_rep.bounded_device.measured.uniquely_scored_points,
        Some(0)
    );
    assert_eq!(
        empty_rep.bounded_device.measured.certified_exclusions,
        Some(0)
    );
    assert_eq!(empty_rep.bounded_device.measured.static_holes, Some(24));

    // Verify decode_device_winner rejects OOB flat ordinal, OOB row-major coords, and bad fallback.
    let flat_argmin_spec = make_spec(
        "oob_flat",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    let pres_ok = 1u32.to_le_bytes();
    let oob_flat_err = decode_device_winner(
        &flat_argmin_spec,
        &SpaceOptInvokeInputs::default(),
        &24i64.to_le_bytes(),
        &pres_ok,
    )
    .expect_err("OOB flat ordinal must fail");
    assert!(matches!(
        oob_flat_err,
        SpaceOptReconcileError::WinnerMismatch { .. }
    ));

    let rm_argmin_spec = make_spec(
        "oob_rm",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let bad_rm_out: Vec<u8> = [0i64, 3i64, 0i64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let oob_rm_err = decode_device_winner(
        &rm_argmin_spec,
        &SpaceOptInvokeInputs::default(),
        &bad_rm_out,
        &pres_ok,
    )
    .expect_err("OOB row-major coordinate must fail");
    assert!(matches!(
        oob_rm_err,
        SpaceOptReconcileError::WinnerMismatch { .. }
    ));

    let pres_empty = 0u32.to_le_bytes();
    let bad_fb_err = decode_device_winner(
        &empty_spec,
        &SpaceOptInvokeInputs::default(),
        &123i64.to_le_bytes(),
        &pres_empty,
    )
    .expect_err("mismatched empty-domain fallback must fail");
    assert!(matches!(
        bad_fb_err,
        SpaceOptReconcileError::WinnerMismatch { .. }
    ));

    // Verify SpaceOptExecutionTier and SpaceOptBackendMatrixRow never conflate
    // CpuKir, MetalEmissionOnly, MetalHardware, and Skipped.
    let cpu_row =
        SpaceOptBackendMatrixRow::from_reconciliation("dials_reconcile", &dials_rep.bounded_device);
    assert_eq!(cpu_row.tier, SpaceOptExecutionTier::CpuKir);
    assert!(!cpu_row.executed_on_hardware);
    assert!(!cpu_row.emission_only);
    assert!(!cpu_row.skipped);

    let emission_row = SpaceOptBackendMatrixRow::metal_emission_only(
        "dials_reconcile",
        SpaceOptExecutionRoute::BoundedDevice,
        "metal_apple_gpu",
        dials_rep
            .bounded_device
            .estimated
            .estimated_peak_scratch_bytes,
        budget.max_scratch_bytes,
        12_345,
    );
    assert_eq!(emission_row.tier, SpaceOptExecutionTier::MetalEmissionOnly);
    assert!(!emission_row.executed_on_hardware);
    assert!(emission_row.emission_only);
    assert!(!emission_row.skipped);

    let hw_rec = SpaceOptRunReconciliation {
        tier: SpaceOptExecutionTier::MetalHardware,
        target_id: "metal_apple_gpu".to_owned(),
        ..dials_rep.bounded_device.clone()
    };
    let hw_row = SpaceOptBackendMatrixRow::from_reconciliation("dials_reconcile", &hw_rec);
    assert_eq!(hw_row.tier, SpaceOptExecutionTier::MetalHardware);
    assert!(hw_row.executed_on_hardware);
    assert!(!hw_row.emission_only);
    assert!(!hw_row.skipped);

    let skipped_row = SpaceOptBackendMatrixRow::skipped(
        "dials_reconcile",
        SpaceOptExecutionRoute::BoundedDevice,
        "metal_apple_gpu",
        "Metal runner unavailable in test environment",
        budget.max_scratch_bytes,
    );
    assert!(matches!(
        skipped_row.tier,
        SpaceOptExecutionTier::Skipped { .. }
    ));
    assert!(!skipped_row.executed_on_hardware);
    assert!(!skipped_row.emission_only);
    assert!(skipped_row.skipped);
    assert_eq!(
        skipped_row.skip_reason.as_deref(),
        Some("Metal runner unavailable in test environment")
    );
}

#[test]
fn space_opt_7_2_dispatch_budget_and_duplicate_scratch_hardening() {
    let clif = Target::cranelift();
    let spec = make_spec(
        "budget_hardening",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::Min),
            capture_names: Vec::new(),
        },
        ArgCoords::Flat,
    );
    let default_budget = SpaceOptDeviceBudgetConfig::default();
    let route = plan_device_space_opt_route(&spec, &clif, &default_budget).expect("route");
    let SpaceOptDeviceRoute::BoundedTiled(tile_plan) = &route else {
        panic!("expected BoundedTiled");
    };

    // 1. Tighter budget than tile_plan.peak_scratch_bytes must be rejected by both
    //    build_bounded_single_program and build_staged_bundle.
    let undersized_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: tile_plan.peak_scratch_bytes - 1,
        ..default_budget
    };
    let single_err = build_bounded_single_program(&spec, tile_plan, &clif, &undersized_budget)
        .expect_err("build_bounded_single_program must reject peak_scratch_bytes > budget");
    assert_eq!(
        single_err,
        SpaceOptDispatchError::InvalidPlan("bounded tile plan peak scratch exceeds budget")
    );

    let bundle_err = build_staged_bundle(&spec, &route, &undersized_budget, &clif)
        .expect_err("build_staged_bundle must reject peak_scratch_bytes > budget");
    assert_eq!(
        bundle_err,
        SpaceOptDispatchError::InvalidPlan("bounded tile plan peak scratch exceeds budget")
    );

    let mismatched_counter_budget = SpaceOptDeviceBudgetConfig {
        enable_work_counters: !default_budget.enable_work_counters,
        ..default_budget
    };
    let counter_err = build_staged_bundle(&spec, &route, &mismatched_counter_budget, &clif)
        .expect_err("build_staged_bundle must reject mismatched enable_work_counters");
    assert_eq!(
        counter_err,
        SpaceOptDispatchError::InvalidPlan(
            "bounded tile plan work counter setting mismatches budget"
        )
    );

    let dense_budget = SpaceOptDeviceBudgetConfig {
        route_preference: SpaceOptDeviceRoutePreference::ForceDense,
        ..default_budget
    };
    let dense_route = plan_device_space_opt_route(&spec, &clif, &dense_budget).expect("dense");
    let SpaceOptDeviceRoute::DenseFactored(dense_plan) = &dense_route else {
        panic!("expected DenseFactored");
    };
    let undersized_dense_budget = SpaceOptDeviceBudgetConfig {
        max_scratch_bytes: dense_plan.peak_scratch_bytes - 1,
        ..dense_budget
    };
    let dense_bundle_err =
        build_staged_bundle(&spec, &dense_route, &undersized_dense_budget, &clif)
            .expect_err("build_staged_bundle must reject dense peak_scratch_bytes > budget");
    assert_eq!(
        dense_bundle_err,
        SpaceOptDispatchError::InvalidPlan("dense plan peak scratch exceeds budget")
    );

    // 2. alloc_program_scratches allows matching lengths for shared scratch name,
    //    but rejects conflicting byte lengths for duplicate scratch name.
    let mut b1 = ProgramBuilder::new("p1", &clif, KernelTier::Default);
    b1.scratch(
        "shared_buf",
        Type::Scalar(ScalarType::U32),
        Size::lit(4),
        ScratchInit::Undefined,
    );
    let p1 = b1.build();

    let mut b2_same = ProgramBuilder::new("p2_same", &clif, KernelTier::Default);
    b2_same.scratch(
        "shared_buf",
        Type::Scalar(ScalarType::U32),
        Size::lit(4),
        ScratchInit::Undefined,
    );
    let p2_same = b2_same.build();

    let mut b3_diff = ProgramBuilder::new("p3_diff", &clif, KernelTier::Default);
    b3_diff.scratch(
        "shared_buf",
        Type::Scalar(ScalarType::U32),
        Size::lit(8),
        ScratchInit::Undefined,
    );
    let p3_diff = b3_diff.build();

    let mut scratches = BTreeMap::new();
    alloc_program_scratches(&p1, &mut scratches).expect("first alloc succeeds");
    alloc_program_scratches(&p2_same, &mut scratches).expect("same-length shared alloc succeeds");
    assert_eq!(scratches.get("shared_buf").map(Vec::len), Some(16));

    let conflict_err = alloc_program_scratches(&p3_diff, &mut scratches)
        .expect_err("conflicting length for shared scratch name must fail");
    assert_eq!(
        conflict_err,
        SpaceOptDispatchError::InvalidPlan(
            "conflicting scratch buffer lengths for shared scratch name"
        )
    );
}
