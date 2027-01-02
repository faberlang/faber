use super::*;
use crate::lower::control::reduction::space_opt::candidate::{ExtremumDirection, NanOrderingPolicy, TieBreakPolicy};
use crate::lower::control::reduction::space_opt::float_contract::{
    FloatComparisonContract, FloatContractionPolicy, FloatDeterminismMode, FloatEvalPolicyIdentity,
    FloatEvaluationContract, FloatScalarWidth, FloatTargetKind, FloatWideningMode, SignedZeroRule,
};
use crate::lower::control::reduction::space_opt::float_enclosure::{
    EnclosureOutcome, FloatAffineRow, FloatAffineRowProblem, FloatFactorTableInput, FloatInterval, FloatPruneDecision,
    evaluate_direct_host_score, prove_host_float_enclosure, prove_prefactored_float_enclosure,
};
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::normalize::TermProvenance;
use crate::lower::control::reduction::space_opt::safety::{ReuseLegality, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::{DefId, HirId};
use radix_lexer::Symbol;
use radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;
use radix_types::{
    FloatPolicy, IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, TypeTable, USER_DEF_ID_BASE,
};
use std::collections::BTreeMap;

fn make_descriptor(space_offset: u32, extents: &[u64], predicate: SpacePredicateExpr) -> SpaceLoweringDescriptor {
    let mut types = TypeTable::new();
    let f64_ty = types.primitive(Primitive::Float);
    let space_def_id = DefId(USER_DEF_ID_BASE + space_offset);
    let axes = extents
        .iter()
        .enumerate()
        .map(|(idx, &extent)| {
            let domain = if extent == 0 {
                SpaceAxisDomain::Values(Vec::new())
            } else {
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(i128::from(extent)),
                    inclusive: false,
                    step: 1,
                }
            };
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + space_offset + 1 + u32::try_from(idx).unwrap_or(0)),
                origin: None,
                name: Symbol(200 + u32::try_from(idx).unwrap_or(0)),
                order: u32::try_from(idx).unwrap_or(0),
                ty: f64_ty,
                domain,
                extent: types.intern_index(IndexExpr::Literal(extent)),
                requires_runtime_uniqueness_check: false,
            }
        })
        .collect();
    let spec = SpaceDomainSpec { space_def_id, type_param_names: Vec::new(), axes, methods: Vec::new(), predicate };
    types.register_space_domain(space_def_id, spec);
    SpaceLoweringDescriptor::from_space_def(space_def_id, &types)
        .expect("registered space")
        .expect("concrete descriptor")
}

fn make_host_contract(direction: ExtremumDirection) -> FloatEvaluationContract {
    FloatEvaluationContract {
        candidate_id: HirId(300),
        policy: FloatEvalPolicyIdentity {
            target: FloatTargetKind::HostClif,
            determinism: FloatDeterminismMode::Deterministic,
            widening: FloatWideningMode::ExactBinary64PerOperation,
            implicit_host_widening_enabled: false,
            default_contraction: FloatContractionPolicy::ExplicitFmaOnly,
            comparison: FloatComparisonContract {
                direction,
                tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
                nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
                signed_zero_rule: SignedZeroRule::PreserveFirstSeenSign,
            },
            is_device_callable: false,
            ordered_partials: GRID_REDUCE_WORKGROUP,
            use_exact_dyadic_sum: false,
        },
        factoring_admitted: false,
        term_width: FloatScalarWidth::F64,
        result_width: FloatScalarWidth::F64,
        operand_widths: Vec::new(),
        rounding_boundaries: Vec::new(),
        exceptional_value_risks: Vec::new(),
        unsupported_ops: Vec::new(),
    }
}

fn simple_safety(legality: ReuseLegality, domain_empty: bool) -> SpaceSafetyReport {
    SpaceSafetyReport {
        legality,
        expr_safety: Default::default(),
        captured_inputs: Default::default(),
        domain_empty,
        admitted_member_count: None,
    }
}

fn enumerate_points(extents: &[u64]) -> Vec<Vec<u64>> {
    let mut out = vec![Vec::with_capacity(extents.len())];
    for &extent in extents {
        let mut next = Vec::new();
        for prefix in out {
            for pos in 0..extent {
                let mut pt = prefix.clone();
                pt.push(pos);
                next.push(pt);
            }
        }
        out = next;
    }
    out
}

fn direct_prefix_extrema(
    problem: &FloatAffineRowProblem,
    contract: &FloatEvaluationContract,
    prefix: &[u64],
) -> Option<(f64, f64)> {
    fn dfs(
        problem: &FloatAffineRowProblem,
        contract: &FloatEvaluationContract,
        cur: &mut Vec<u64>,
        best: &mut Option<(f64, f64)>,
    ) {
        if cur.len() == problem.axis_values.len() {
            let score = evaluate_direct_host_score(problem, cur, contract).expect("direct score");
            *best = Some(match *best {
                None => (score, score),
                Some((lo, hi)) => (lo.min(score), hi.max(score)),
            });
            return;
        }
        let axis = cur.len();
        for pos in 0..problem.axis_values[axis].len() {
            cur.push(pos as u64);
            dfs(problem, contract, cur, best);
            cur.pop();
        }
    }

    let mut cur = prefix.to_vec();
    let mut best = None;
    dfs(problem, contract, &mut cur, &mut best);
    best
}

fn prefactored_point_score(input: &FloatFactorTableInput, pt: &[u64]) -> f64 {
    let mut sum = input.constant;
    for (&axis, vals) in &input.unary_cells {
        sum += vals[pt[axis] as usize];
    }
    for (&(left, right), vals) in &input.pair_cells {
        let right_extent = input.layout.extents[right] as usize;
        sum += vals[(pt[left] as usize) * right_extent + (pt[right] as usize)];
    }
    sum
}

#[test]
fn space_opt_5_3_floor_quantization_s4_negative_and_grid_edge_bounds() {
    // 1) Exact #3096 acceptance check: S = 4 (scale_exp = 2), x0 = -0.125, x1 = 0.375.
    let s4 = FixedPointScale::new(2).expect("S = 4");
    assert_eq!(s4.factor_i128(), 4);

    let q0_scaled = quantize_floor_exact_scaled(-1, 3, s4).expect("q0 scaled");
    let q1_scaled = quantize_floor_exact_scaled(3, 3, s4).expect("q1 scaled");
    assert_eq!(q0_scaled, -1);
    assert_eq!(q1_scaled, 1);

    let q0_f64 = quantize_floor_f64(-0.125, s4).expect("q0 f64");
    let q1_f64 = quantize_floor_f64(0.375, s4).expect("q1 f64");
    assert_eq!(q0_f64, -1);
    assert_eq!(q1_f64, 1);

    let big_q = q0_f64 + q1_f64;
    let m = 2_i128;
    let scaled_true_sum = 1_i128; // 4 * (-0.125 + 0.375) = 4 * 0.25 = 1
    assert_eq!(big_q, 0);
    assert!(big_q <= scaled_true_sum && scaled_true_sum < big_q + m);

    // Explicitly show Rust `/` truncation toward zero violates q <= S * x on negative sub-grid terms:
    let trunc_q0 = (-1_i128) / 2;
    assert_eq!(trunc_q0, 0);
    assert_ne!(trunc_q0, q0_scaled);
    assert!((trunc_q0 as f64) > 4.0 * (-0.125));

    // 2) Grid-edge terms (exact multiples of 1/S) and sub-grid terms across both signs.
    for &(val, expected_floor) in &[
        (-1.0_f64, -4_i128),
        (-0.5, -2),
        (-0.25, -1),
        (-0.0625, -1),
        (-0.0, 0),
        (0.0, 0),
        (0.0625, 0),
        (0.25, 1),
        (0.5, 2),
        (1.0, 4),
    ] {
        let q = quantize_floor_f64(val, s4).expect("grid edge f64");
        assert_eq!(q, expected_floor, "for val={val}");
        assert!((q as f64) <= 4.0 * val && 4.0 * val < ((q + 1) as f64));
    }

    assert_eq!(quantize_floor_exact_scaled(-3, 1, s4).expect("upscale"), -6);
    assert_eq!(quantize_floor_exact_scaled(5, 2, s4).expect("same scale"), 5);
    assert_eq!(quantize_floor_exact_scaled(i128::MAX, 200, s4).expect("shift>=127 pos"), 0);
    assert_eq!(quantize_floor_exact_scaled(-1, 200, s4).expect("shift>=127 neg"), -1);
    assert_eq!(quantize_floor_exact_scaled(i128::MIN, 129, s4).expect("shift>=127 min"), -1);

    // 3) Close competing scores collapsing to the same screened integer Q under coarse S = 4,
    //    plus zero-constant omission reducing m by 1 while logical_cell_count stays much larger.
    let desc = make_descriptor(10, &[3, 2], SpacePredicateExpr::bool(true));
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 2],
        present_unary_axes: vec![0, 1],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");
    assert_eq!(layout.logical_cell_count, 12);

    let close_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 0.125, -0.125]), (1, vec![0.0, 0.0625])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.375])]),
        provenance: vec![TermProvenance { expr_id: HirId(11), helper_callee: None }],
    };
    let contract = make_host_contract(ExtremumDirection::Min);
    let source_plan =
        prove_prefactored_float_enclosure(&close_input, &desc, &safety, &contract, 1, ExtremumDirection::Min)
            .expect("source plan");

    let plan_omitted = FixedPointScreenPlan::from_enclosure(
        &source_plan,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: s4,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: true,
        },
    )
    .expect("omitted zero const plan");
    let plan_kept = FixedPointScreenPlan::from_enclosure(
        &source_plan,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: s4,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: false,
        },
    )
    .expect("kept zero const plan");

    assert!(plan_omitted.centering.constant_omitted);
    assert!(!plan_kept.centering.constant_omitted);
    assert_eq!(plan_omitted.contributing_terms_per_score, 3);
    assert_eq!(plan_kept.contributing_terms_per_score, 4);
    assert!(plan_omitted.contributing_terms_per_score < layout.logical_cell_count);
    assert_eq!(contributing_terms_per_score(&layout, true).expect("m omitted"), 3);
    assert_eq!(contributing_terms_per_score(&layout, false).expect("m kept"), 4);

    // Distinct direct scores (0.0 vs 0.125 vs 0.1875) collide onto screened Q = 0, enclosed in [0.0, 0.75].
    for pt in [[0_u64, 0], [1, 0], [1, 1]] {
        assert_eq!(
            plan_omitted.screen_point(&pt),
            ScreenedEvaluation::Bounded { screened_sum_q: 0, interval: FloatInterval { lo: 0.0, hi: 0.75 } }
        );
    }
    for pt in enumerate_points(desc.extents()) {
        let direct = prefactored_point_score(&close_input, &pt);
        let ScreenedEvaluation::Bounded { interval, .. } = plan_omitted.screen_point(&pt) else {
            panic!("expected bounded point");
        };
        assert!(interval.contains(direct), "point {pt:?}: direct={direct} not in {interval:?}");
    }

    // Contact, competing close incumbent, None, NaN, and ±inf never falsely prune.
    let prefix_1 = plan_omitted.screen_prefix(&[1]);
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, Some(0.0)),
        FloatPruneDecision::Keep
    );
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, Some(0.1875)),
        FloatPruneDecision::Keep
    );
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, None),
        FloatPruneDecision::Unseeded
    );
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, Some(f64::NAN)),
        FloatPruneDecision::Keep
    );
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, Some(f64::INFINITY)),
        FloatPruneDecision::Keep
    );
    assert_eq!(
        plan_omitted.decide_screened_prefix_pruning(&prefix_1, Some(f64::NEG_INFINITY)),
        FloatPruneDecision::Keep
    );

    // Non-zero constant is NOT omitted even when omit_zero_constant == true.
    let mut nonzero_const_input = close_input.clone();
    nonzero_const_input.constant = 0.25;
    let nonzero_source =
        prove_prefactored_float_enclosure(&nonzero_const_input, &desc, &safety, &contract, 1, ExtremumDirection::Min)
            .expect("nonzero source");
    let nonzero_screen = FixedPointScreenPlan::from_enclosure(
        &nonzero_source,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: s4,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: true,
        },
    )
    .expect("nonzero screen");
    assert!(!nonzero_screen.centering.constant_omitted);
    assert_eq!(nonzero_screen.contributing_terms_per_score, 4);

    // Uncentered constant == 0 + omit_zero_constant == true + Centered produces non-zero
    // centered_baseline_scaled so constant_omitted == false and m includes the baseline!
    let centered_from_zero = FixedPointScreenPlan::from_enclosure(
        &source_plan,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: s4,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Centered,
            omit_zero_constant: true,
        },
    )
    .expect("centered from zero constant");
    assert_eq!(centered_from_zero.centering.uncentered_constant_scaled, 0);
    assert_ne!(centered_from_zero.centering.centered_baseline_scaled, 0);
    assert!(!centered_from_zero.centering.constant_omitted);
    assert_eq!(centered_from_zero.contributing_terms_per_score, 4);

    // EmptySuffix prefix evaluation & pruning verdict.
    let empty_suffix_desc = make_descriptor(15, &[2, 0], SpacePredicateExpr::bool(true));
    let empty_suffix_problem =
        FloatAffineRowProblem { axis_values: vec![vec![0.0, 1.0], Vec::new()], scalar_constant: 0.0, rows: Vec::new() };
    let empty_suffix_source = prove_host_float_enclosure(
        &empty_suffix_problem,
        &empty_suffix_desc,
        &safety,
        &contract,
        1,
        ExtremumDirection::Min,
    )
    .expect("empty suffix source");
    let empty_suffix_screen = FixedPointScreenPlan::from_enclosure(
        &empty_suffix_source,
        &empty_suffix_desc,
        &safety,
        FixedPointScreenConfig {
            scale: s4,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: true,
        },
    )
    .expect("empty suffix screen");
    let empty_eval = empty_suffix_screen.screen_prefix(&[0]);
    assert_eq!(empty_eval, ScreenedPrefixEvaluation::EmptySuffix);
    assert_eq!(
        empty_suffix_screen.decide_screened_prefix_pruning(&empty_eval, Some(0.0)),
        FloatPruneDecision::EmptySuffix
    );
}

#[test]
fn space_opt_5_3_uncentered_and_centered_capacity_proof_and_prefix_composition() {
    // Part A: Mixed-sign multi-axis dyadic fixture across Min/Max, all splits 0..=3,
    // both Uncentered and Centered, both I32 and I64.
    let desc = make_descriptor(30, &[3, 3, 2], SpacePredicateExpr::bool(true));
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let dyadic_problem = FloatAffineRowProblem {
        axis_values: vec![vec![-1.25, 0.375, 2.5], vec![-0.75, 0.0625, 1.5], vec![-0.5, 1.125]],
        scalar_constant: -0.25,
        rows: vec![
            FloatAffineRow {
                weight: 1.5,
                constant: -0.75,
                axis_coeffs: vec![(0, 0.5), (1, -1.25), (2, 0.25)],
                provenance: Some(TermProvenance { expr_id: HirId(310), helper_callee: None }),
            },
            FloatAffineRow {
                weight: -0.5,
                constant: 0.375,
                axis_coeffs: vec![(0, -0.75), (1, 0.5), (2, 1.5)],
                provenance: Some(TermProvenance { expr_id: HirId(311), helper_callee: None }),
            },
        ],
    };

    let s8 = FixedPointScale::new(3).expect("S = 8");
    for split_depth in 0..=3 {
        for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
            let contract = make_host_contract(direction);
            let source_plan =
                prove_host_float_enclosure(&dyadic_problem, &desc, &safety, &contract, split_depth, direction)
                    .expect("dyadic source plan");
            let (global_min, global_max) = direct_prefix_extrema(&dyadic_problem, &contract, &[]).expect("global");

            for centering in [ScreeningCenteringMode::Uncentered, ScreeningCenteringMode::Centered] {
                for carrier_width in [ScreenCarrierWidth::I32, ScreenCarrierWidth::I64] {
                    let screen = FixedPointScreenPlan::from_enclosure(
                        &source_plan,
                        &desc,
                        &safety,
                        FixedPointScreenConfig { scale: s8, carrier_width, centering, omit_zero_constant: true },
                    )
                    .expect("screen plan");

                    for pt in enumerate_points(desc.extents()) {
                        let direct = evaluate_direct_host_score(&dyadic_problem, &pt, &contract).expect("direct");
                        let ScreenedEvaluation::Bounded { interval, .. } = screen.screen_point(&pt) else {
                            panic!("expected bounded point");
                        };
                        assert!(
                            interval.contains(direct),
                            "split={split_depth}, dir={direction:?}, pt={pt:?}, direct={direct}, iv={interval:?}"
                        );
                    }

                    for prefix in enumerate_points(&desc.extents()[..split_depth]) {
                        let (exact_min, exact_max) =
                            direct_prefix_extrema(&dyadic_problem, &contract, &prefix).expect("prefix extrema");
                        let eval = screen.screen_prefix(&prefix);
                        match direction {
                            ExtremumDirection::Min => {
                                let lo = eval.lo().expect("Min lower bound");
                                assert!(lo <= exact_min, "lo={lo} > exact_min={exact_min}");
                                assert_eq!(
                                    screen.decide_screened_prefix_pruning(&eval, Some(lo)),
                                    FloatPruneDecision::Keep
                                );
                                if lo > global_min {
                                    assert_eq!(
                                        screen.decide_screened_prefix_pruning(&eval, Some(global_min)),
                                        FloatPruneDecision::EliminateStrict
                                    );
                                    assert!(exact_min > global_min);
                                }
                            }
                            ExtremumDirection::Max => {
                                let hi = eval.hi().expect("Max upper bound");
                                assert!(hi >= exact_max, "hi={hi} < exact_max={exact_max}");
                                assert_eq!(
                                    screen.decide_screened_prefix_pruning(&eval, Some(hi)),
                                    FloatPruneDecision::Keep
                                );
                                if hi < global_max {
                                    assert_eq!(
                                        screen.decide_screened_prefix_pruning(&eval, Some(global_max)),
                                        FloatPruneDecision::EliminateStrict
                                    );
                                    assert!(exact_max < global_max);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Part B: Large-offset table overflowing I32 when Uncentered, succeeding when Centered.
    let big_desc = make_descriptor(40, &[3, 2], SpacePredicateExpr::bool(true));
    let big_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 2],
        present_unary_axes: vec![0, 1],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("big layout");

    let big_input = FloatFactorTableInput {
        layout: big_layout,
        constant: -700_000_000.0,
        unary_cells: BTreeMap::from([
            (0, vec![1_000_000_000.0, 1_000_000_000.5, 1_000_000_001.25]),
            (1, vec![500_000_000.0, 500_000_000.75]),
        ]),
        pair_cells: BTreeMap::from([(
            (0, 1),
            vec![
                -800_000_000.0,
                -799_999_999.75,
                -800_000_000.5,
                -799_999_999.25,
                -800_000_001.0,
                -799_999_999.5,
            ],
        )]),
        provenance: Vec::new(),
    };

    let s4 = FixedPointScale::new(2).expect("S = 4");
    for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
        let contract = make_host_contract(direction);
        let source_plan = prove_prefactored_float_enclosure(&big_input, &big_desc, &safety, &contract, 1, direction)
            .expect("big source plan");

        assert_eq!(
            FixedPointScreenPlan::from_enclosure(
                &source_plan,
                &big_desc,
                &safety,
                FixedPointScreenConfig {
                    scale: s4,
                    carrier_width: ScreenCarrierWidth::I32,
                    centering: ScreeningCenteringMode::Uncentered,
                    omit_zero_constant: true,
                },
            ),
            Err(FloatScreenDecline::CapacityOverflow)
        );

        let centered_i32 = FixedPointScreenPlan::from_enclosure(
            &source_plan,
            &big_desc,
            &safety,
            FixedPointScreenConfig {
                scale: s4,
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Centered,
                omit_zero_constant: true,
            },
        )
        .expect("centered I32 succeeds");

        let sum_offsets = centered_i32.centering.unary_offsets_scaled[&0]
            + centered_i32.centering.unary_offsets_scaled[&1]
            + centered_i32.centering.pair_offsets_scaled[&(0, 1)];
        assert_eq!(
            centered_i32.centering.centered_baseline_scaled,
            centered_i32.centering.uncentered_constant_scaled + sum_offsets
        );

        for pt in enumerate_points(big_desc.extents()) {
            let direct = prefactored_point_score(&big_input, &pt);
            let ScreenedEvaluation::Bounded { interval, .. } = centered_i32.screen_point(&pt) else {
                panic!("expected bounded centered point");
            };
            assert!(interval.contains(direct), "pt={pt:?}, direct={direct}, iv={interval:?}");
        }

        for p0 in 0..3 {
            let mut exact_min = f64::INFINITY;
            let mut exact_max = f64::NEG_INFINITY;
            for p1 in 0..2 {
                let s = prefactored_point_score(&big_input, &[p0, p1]);
                exact_min = exact_min.min(s);
                exact_max = exact_max.max(s);
            }
            let eval = centered_i32.screen_prefix(&[p0]);
            match direction {
                ExtremumDirection::Min => assert!(eval.lo().expect("lo") <= exact_min),
                ExtremumDirection::Max => assert!(eval.hi().expect("hi") >= exact_max),
            }
        }
    }

    // Part C: Source error composition:
    // (i) conversion_error_units == 1 (outward_from_scaled_i128 already rounds conversion outward):
    //     Q == 0 at [0, 0] stays Bounded([0.0, 3.0]) rather than needlessly returning Unknown.
    let p25 = 2.0_f64.powi(25);
    let p26 = 2.0_f64.powi(26);
    let ulp_desc = make_descriptor(50, &[3, 3], SpacePredicateExpr::bool(true));
    let ulp_problem = FloatAffineRowProblem {
        axis_values: vec![vec![p25, p25 + 3.0, p26 + 1.0], vec![p25, p25 + 3.0, p26 + 1.0]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow {
            weight: 5.0,
            constant: 0.0,
            axis_coeffs: vec![(0, 1.0), (1, -1.0)],
            provenance: None,
        }],
    };
    let s1 = FixedPointScale::new(0).expect("S = 1");
    for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
        let ulp_contract = make_host_contract(direction);
        let ulp_source = prove_host_float_enclosure(&ulp_problem, &ulp_desc, &safety, &ulp_contract, 0, direction)
            .expect("ulp source");
        assert_eq!(ulp_source.limits.conversion_error_units, 1);

        let ulp_screen = FixedPointScreenPlan::from_enclosure(
            &ulp_source,
            &ulp_desc,
            &safety,
            FixedPointScreenConfig {
                scale: s1,
                carrier_width: ScreenCarrierWidth::I64,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        )
        .expect("ulp screen");
        assert_eq!(ulp_screen.point_source_error_ulps, 0);
        assert_eq!(ulp_screen.extra_source_error_ulps, 0);

        // Q == 0 at [0, 0] remains Bounded!
        let ScreenedEvaluation::Bounded { screened_sum_q: q00, interval: iv00 } = ulp_screen.screen_point(&[0, 0])
        else {
            panic!("expected bounded zero point when conversion_error_units=1");
        };
        assert_eq!(q00, 0);
        assert!(iv00.contains(0.0));

        // Non-zero source table_construction / summation / bound_evaluation error units
        // widen non-zero endpoints outward by the exact ULP count.
        let mut explicit_ulp_source = ulp_source.clone();
        explicit_ulp_source.limits.table_construction_error_units = 1;
        explicit_ulp_source.limits.summation_error_units = 2;
        explicit_ulp_source.limits.bound_evaluation_error_units = 1;
        let widened_screen = FixedPointScreenPlan::from_enclosure(
            &explicit_ulp_source,
            &ulp_desc,
            &safety,
            FixedPointScreenConfig {
                scale: s1,
                carrier_width: ScreenCarrierWidth::I64,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        )
        .expect("widened screen");
        assert_eq!(widened_screen.point_source_error_ulps, 3);
        assert_eq!(widened_screen.extra_source_error_ulps, 4);

        let ScreenedEvaluation::Bounded { screened_sum_q, interval } = widened_screen.screen_point(&[0, 1]) else {
            panic!("expected bounded non-zero point");
        };
        let direct_01 = evaluate_direct_host_score(&ulp_problem, &[0, 1], &ulp_contract).expect("direct 01");
        let base_lo = outward_from_scaled_i128(screened_sum_q, 0)
            .expect("base lo")
            .lo;
        let base_hi =
            outward_from_scaled_i128(screened_sum_q + i128::from(widened_screen.contributing_terms_per_score), 0)
                .expect("base hi")
                .hi;
        assert_eq!(interval.lo, base_lo.next_down().next_down().next_down());
        assert_eq!(interval.hi, base_hi.next_up().next_up().next_up());
        assert!(interval.contains(direct_01));

        let (exact_min, exact_max) = direct_prefix_extrema(&ulp_problem, &ulp_contract, &[]).expect("extrema");
        let prefix_eval = widened_screen.screen_prefix(&[]);
        match direction {
            ExtremumDirection::Min => assert!(prefix_eval.lo().expect("min lo") <= exact_min),
            ExtremumDirection::Max => assert!(prefix_eval.hi().expect("max hi") >= exact_max),
        }
    }

    let unit = FloatInterval { lo: 1.0, hi: 2.0 };
    assert_eq!(expand_interval_outward_ulps(unit, 0), Some(unit));
    assert_eq!(
        expand_interval_outward_ulps(unit, 1),
        Some(FloatInterval { lo: 1.0_f64.next_down(), hi: 2.0_f64.next_up() })
    );
    assert_eq!(expand_interval_outward_ulps(FloatInterval { lo: 0.0, hi: 1.0 }, 1), None);
}

#[test]
fn space_opt_5_3_declines_overflow_invalid_scale_nonfinite_and_missing_error_bound() {
    let desc = make_descriptor(60, &[2, 2], SpacePredicateExpr::bool(true));
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let contract_min = make_host_contract(ExtremumDirection::Min);
    let contract_max = make_host_contract(ExtremumDirection::Max);
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: vec![0, 1],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");

    // 1) Invalid scale rejected prior to any cast.
    assert_eq!(
        FixedPointScale::new(MAX_SCREEN_SCALE_EXP + 1),
        Err(FloatScreenDecline::InvalidScale { scale_exp: MAX_SCREEN_SCALE_EXP + 1 })
    );
    assert_eq!(
        FixedPointScale::new(u16::MAX),
        Err(FloatScreenDecline::InvalidScale { scale_exp: u16::MAX })
    );

    // 2) Nonfinite and subnormal inputs to quantize_floor_f64 decline before any cast.
    let s4 = FixedPointScale::new(2).expect("S = 4");
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        -f64::from_bits(1),
        1.0e-310,
    ] {
        assert_eq!(quantize_floor_f64(bad, s4), Err(FloatScreenDecline::NonFiniteOrSubnormalTerm));
    }
    assert_eq!(
        quantize_floor_f64(2.0_f64.powi(120), FixedPointScale::new(10).expect("S=1024")),
        Err(FloatScreenDecline::CapacityOverflow)
    );

    // 3) Overflow cases in I32 while Phase 5.2 FloatEnclosurePlan & direct evaluation continue unaffected.
    // 3a) Cell overflow in I32.
    let cell_overflow_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 3_000_000_000.0]), (1, vec![0.0, 1.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    let cell_source = prove_prefactored_float_enclosure(
        &cell_overflow_input,
        &desc,
        &safety,
        &contract_min,
        1,
        ExtremumDirection::Min,
    )
    .expect("phase 5.2 succeeds");
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(
            &cell_source,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(0).expect("S=1"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        ),
        Err(FloatScreenDecline::CapacityOverflow)
    );
    assert_eq!(
        cell_source.enclose_point(&[1, 1]),
        EnclosureOutcome::Enclosed(FloatInterval { lo: 3_000_000_001.0, hi: 3_000_000_001.0 })
    );

    // 3b) Partial-sum overflow in I32 (each cell fits I32, sum overflows I32).
    let partial_overflow_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 1_500_000_000.0]), (1, vec![0.0, 1_500_000_000.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    let partial_source = prove_prefactored_float_enclosure(
        &partial_overflow_input,
        &desc,
        &safety,
        &contract_min,
        1,
        ExtremumDirection::Min,
    )
    .expect("phase 5.2 succeeds");
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(
            &partial_source,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(0).expect("S=1"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        ),
        Err(FloatScreenDecline::CapacityOverflow)
    );

    // 3c) Q + m overflow in I32 (Q_max = i32::MAX, m = 2 -> Q + m overflows i32::MAX).
    let q_plus_m_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, f64::from(i32::MAX)]), (1, vec![0.0, 0.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0, 0.0, 1.0])]),
        provenance: Vec::new(),
    };
    let q_plus_m_source =
        prove_prefactored_float_enclosure(&q_plus_m_input, &desc, &safety, &contract_min, 1, ExtremumDirection::Min)
            .expect("phase 5.2 succeeds");
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(
            &q_plus_m_source,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(0).expect("S=1"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        ),
        Err(FloatScreenDecline::CapacityOverflow)
    );

    // 3d) Prefix-bound total_bound (+ m) overflow in I32 for Max even when every point Q + m fits I32!
    let prefix_total_overflow_input = FloatFactorTableInput {
        layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 0.0]), (1, vec![0.0, 1_500_000_000.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![1_500_000_000.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    let prefix_total_overflow_source = prove_prefactored_float_enclosure(
        &prefix_total_overflow_input,
        &desc,
        &safety,
        &contract_max,
        0,
        ExtremumDirection::Max,
    )
    .expect("phase 5.2 succeeds");
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(
            &prefix_total_overflow_source,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(0).expect("S=1"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        ),
        Err(FloatScreenDecline::CapacityOverflow)
    );

    let only_u1_pair_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: vec![1],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("only u1+pair layout");
    let total_plus_m_input = FloatFactorTableInput {
        layout: only_u1_pair_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(1, vec![0.0, 1_000_000_000.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![1_147_483_647.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    let total_plus_m_source = prove_prefactored_float_enclosure(
        &total_plus_m_input,
        &desc,
        &safety,
        &contract_max,
        0,
        ExtremumDirection::Max,
    )
    .expect("phase 5.2 succeeds");
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(
            &total_plus_m_source,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(0).expect("S=1"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        ),
        Err(FloatScreenDecline::CapacityOverflow)
    );

    // 4) Missing / unbounded source error proof & policy mismatches decline cleanly.
    let valid_problem = FloatAffineRowProblem {
        axis_values: vec![vec![0.5, 1.5], vec![-0.25, 0.75]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow {
            weight: 1.0,
            constant: 0.25,
            axis_coeffs: vec![(0, 1.0), (1, -0.5)],
            provenance: None,
        }],
    };
    let valid_source =
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &contract_min, 1, ExtremumDirection::Min)
            .expect("valid source");
    let valid_cfg = FixedPointScreenConfig {
        scale: s4,
        carrier_width: ScreenCarrierWidth::I32,
        centering: ScreeningCenteringMode::Uncentered,
        omit_zero_constant: true,
    };

    // Mismatched descriptor ([3, 3, 3]) against [2, 2] source_plan declines with LayoutMismatch.
    let wrong_desc = make_descriptor(65, &[3, 3, 3], SpacePredicateExpr::bool(true));
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&valid_source, &wrong_desc, &safety, valid_cfg),
        Err(FloatScreenDecline::LayoutMismatch)
    );

    let mut overflow_ulps_source = valid_source.clone();
    overflow_ulps_source.limits.table_construction_error_units = u64::MAX;
    overflow_ulps_source.limits.summation_error_units = 1;
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&overflow_ulps_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::MissingSourceErrorBound)
    );

    let mut missing_conv_source = valid_source.clone();
    missing_conv_source.limits.max_factored_intermediate_abs = (1_i128 << 53) + 1;
    missing_conv_source.limits.conversion_error_units = 0;
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&missing_conv_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::MissingSourceErrorBound)
    );

    let mut bad_direct_bound_source = valid_source.clone();
    bad_direct_bound_source.limits.max_direct_intermediate_abs = (1_i128 << 53) + 1;
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&bad_direct_bound_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::MissingSourceErrorBound)
    );

    let mut device_policy_source = valid_source.clone();
    device_policy_source.limits.policy.target = FloatTargetKind::DeviceKir { target_id: Some("metal".to_owned()) };
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&device_policy_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::PolicyMismatch)
    );

    let mut callable_policy_source = valid_source.clone();
    callable_policy_source.limits.policy.is_device_callable = true;
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&callable_policy_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::PolicyMismatch)
    );

    let mut unwidened_policy_source = valid_source.clone();
    unwidened_policy_source.limits.policy.widening = FloatWideningMode::PolicyFloatUnwidened(FloatPolicy::Trapping);
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&unwidened_policy_source, &desc, &safety, valid_cfg),
        Err(FloatScreenDecline::PolicyMismatch)
    );

    // 5) Masked safety on a hole descriptor proved directly declines cleanly; runtime OOB returns Unknown.
    let eq0 = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
    };
    let hole_desc = make_descriptor(70, &[2, 2], SpacePredicateExpr::not(eq0));
    let hole_source =
        prove_host_float_enclosure(&valid_problem, &hole_desc, &safety, &contract_min, 1, ExtremumDirection::Min)
            .expect("hole source");
    let masked_safety = simple_safety(ReuseLegality::GuardedByMaskOnly { guarded_exprs: vec![HirId(9)] }, false);
    assert_eq!(
        FixedPointScreenPlan::from_enclosure(&hole_source, &hole_desc, &masked_safety, valid_cfg),
        Err(FloatScreenDecline::PrefixBoundDeclined(
            PrefixBoundDecline::MaskedReadRequiresGuard
        ))
    );

    let valid_screen =
        FixedPointScreenPlan::from_enclosure(&valid_source, &desc, &safety, valid_cfg).expect("valid screen");
    assert!(matches!(
        valid_screen.screen_point(&[99, 0]),
        ScreenedEvaluation::Unknown(ScreenUnknownReason::PositionOutOfBounds { .. })
    ));
    let oob_prefix = valid_screen.screen_prefix(&[0, 1]);
    assert!(matches!(oob_prefix, ScreenedPrefixEvaluation::Unknown(_)));
    assert_eq!(
        valid_screen.decide_screened_prefix_pruning(&oob_prefix, Some(-1000.0)),
        FloatPruneDecision::UnknownKeep
    );
}
