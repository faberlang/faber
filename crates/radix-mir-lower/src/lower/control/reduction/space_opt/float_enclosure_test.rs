use super::*;
use crate::lower::control::reduction::space_opt::candidate::{ExtremumDirection, NanOrderingPolicy, TieBreakPolicy};
use crate::lower::control::reduction::space_opt::float_contract::{
    FloatArithOp, FloatComparisonContract, FloatContractionPolicy, FloatDeterminismMode, FloatEvalPolicyIdentity,
    FloatEvaluationContract, FloatExceptionalRisk, FloatExceptionalRiskKind, FloatOperandKind, FloatOperandRecord,
    FloatRoundingBoundary, FloatScalarWidth, FloatSumRule, FloatTargetKind, FloatUnsupportedOp, FloatUnsupportedOpKind,
    FloatWideningMode, SignedZeroRule,
};
use crate::lower::control::reduction::space_opt::layout::{
    FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout, PairFactorSlice,
};
use crate::lower::control::reduction::space_opt::normalize::TermProvenance;
use crate::lower::control::reduction::space_opt::safety::{ReuseLegality, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::Magnus;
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
                name: Symbol(100 + u32::try_from(idx).unwrap_or(0)),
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

fn make_host_contract(direction: ExtremumDirection, use_exact_dyadic_sum: bool) -> FloatEvaluationContract {
    FloatEvaluationContract {
        candidate_id: HirId(100),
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
            use_exact_dyadic_sum,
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
    is_legal: &dyn Fn(&[u64]) -> bool,
) -> Option<(f64, f64)> {
    fn dfs(
        problem: &FloatAffineRowProblem,
        contract: &FloatEvaluationContract,
        cur: &mut Vec<u64>,
        is_legal: &dyn Fn(&[u64]) -> bool,
        best: &mut Option<(f64, f64)>,
    ) {
        if cur.len() == problem.axis_values.len() {
            if !is_legal(cur) {
                return;
            }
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
            dfs(problem, contract, cur, is_legal, best);
            cur.pop();
        }
    }

    let mut cur = prefix.to_vec();
    let mut best = None;
    dfs(problem, contract, &mut cur, is_legal, &mut best);
    best
}

#[test]
fn space_opt_5_2_exact_integral_and_mixed_sign_dyadic_enclosures_match_direct() {
    // Part A: Dials extended with a = 9 in f64 (exact integral binary64).
    let dials_desc = make_descriptor(10, &[4, 3, 2], SpacePredicateExpr::bool(true));
    let dials_safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let dials_prov_0 = TermProvenance { expr_id: HirId(501), helper_callee: None };
    let dials_prov_1 = TermProvenance { expr_id: HirId(502), helper_callee: Some(DefId(42)) };
    let dials_problem = FloatAffineRowProblem {
        axis_values: vec![vec![0.0, 2.0, 1.0, 9.0], vec![0.0, 1.0, 3.0], vec![0.0, 2.0]],
        scalar_constant: 0.0,
        rows: vec![
            FloatAffineRow {
                weight: 1.0,
                constant: -4.0,
                axis_coeffs: vec![(0, 1.0), (1, 1.0), (2, 1.0)],
                provenance: Some(dials_prov_0),
            },
            FloatAffineRow {
                weight: 1.0,
                constant: -1.0,
                axis_coeffs: vec![(0, 2.0), (1, -1.0), (2, 2.0)],
                provenance: Some(dials_prov_1),
            },
        ],
    };

    for split_depth in 0..=3 {
        for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
            let contract = make_host_contract(direction, false);
            let plan = prove_host_float_enclosure(
                &dials_problem,
                &dials_desc,
                &dials_safety,
                &contract,
                split_depth,
                direction,
            )
            .expect("dials exact integral plan");

            assert_eq!(plan.limits.family, AdmittedFloatFamily::ExactIntegralBinary64);
            assert_eq!(plan.limits.input_scale_exp, 0);
            assert_eq!(plan.limits.score_scale_exp, 0);
            assert_eq!(plan.limits.table_construction_error_units, 0);
            assert_eq!(plan.limits.summation_error_units, 0);
            assert_eq!(plan.limits.conversion_error_units, 0);
            assert_eq!(plan.limits.bound_evaluation_error_units, 0);
            assert_eq!(plan.limits.direct_term_provenance, vec![dials_prov_0, dials_prov_1]);

            for point in enumerate_points(dials_desc.extents()) {
                let direct = evaluate_direct_host_score(&dials_problem, &point, &contract).expect("direct");
                let EnclosureOutcome::Enclosed(interval) = plan.enclose_point(&point) else {
                    panic!("expected enclosed point");
                };
                assert!(interval.is_zero_width());
                assert_eq!(interval.lo.to_bits(), direct.to_bits());
            }

            for prefix in enumerate_points(&dials_desc.extents()[..split_depth]) {
                let (exact_min, exact_max) =
                    direct_prefix_extrema(&dials_problem, &contract, &prefix, &|_| true).expect("completions");
                let outcome = plan.enclose_prefix(&prefix);
                let EnclosureOutcome::Enclosed(interval) = outcome else {
                    panic!("expected enclosed prefix");
                };
                match direction {
                    ExtremumDirection::Min => assert!(interval.lo <= exact_min),
                    ExtremumDirection::Max => assert!(interval.hi >= exact_max),
                }
                if split_depth == 3 {
                    assert!(interval.is_zero_width());
                    assert_eq!(interval.lo.to_bits(), exact_min.to_bits());
                }
            }
        }
    }

    // Specific Dials a = 9 (index 3) check: lower bound 248.0 <= 260.0 and strict pruning against 1.0.
    let dials_min_contract = make_host_contract(ExtremumDirection::Min, false);
    let dials_d1 = prove_host_float_enclosure(
        &dials_problem,
        &dials_desc,
        &dials_safety,
        &dials_min_contract,
        1,
        ExtremumDirection::Min,
    )
    .expect("dials d1");
    let a9_enclosure = dials_d1.enclose_prefix(&[3]);
    assert_eq!(a9_enclosure, EnclosureOutcome::Enclosed(FloatInterval { lo: 248.0, hi: 248.0 }));
    let (a9_direct_min, _) =
        direct_prefix_extrema(&dials_problem, &dials_min_contract, &[3], &|_| true).expect("a9 completions");
    assert_eq!(a9_direct_min.to_bits(), 260.0_f64.to_bits());
    assert_eq!(
        decide_float_prefix_pruning(&a9_enclosure, Some(1.0), ExtremumDirection::Min),
        FloatPruneDecision::EliminateStrict
    );

    // Part B: Mixed-sign dyadic fixture (quarters, eighths, sixteenths, mixed-sign weights & constants).
    let dyadic_desc = make_descriptor(20, &[3, 3, 2], SpacePredicateExpr::bool(true));
    let dyadic_safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let dyadic_problem = FloatAffineRowProblem {
        axis_values: vec![vec![-1.25, 0.375, 2.5], vec![-0.75, 0.0625, 1.5], vec![-0.5, 1.125]],
        scalar_constant: -0.25,
        rows: vec![
            FloatAffineRow {
                weight: 1.5,
                constant: -0.75,
                axis_coeffs: vec![(0, 0.5), (1, -1.25), (2, 0.25)],
                provenance: Some(TermProvenance { expr_id: HirId(601), helper_callee: None }),
            },
            FloatAffineRow {
                weight: -0.5,
                constant: 0.375,
                axis_coeffs: vec![(0, -0.75), (1, 0.5), (2, 1.5)],
                provenance: Some(TermProvenance { expr_id: HirId(602), helper_callee: None }),
            },
        ],
    };

    for use_exact_sum in [false, true] {
        for split_depth in 0..=3 {
            for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
                let mut contract = make_host_contract(direction, use_exact_sum);
                if !use_exact_sum {
                    contract
                        .rounding_boundaries
                        .push(FloatRoundingBoundary::InnerSum {
                            expr_id: HirId(610),
                            term_width: FloatScalarWidth::F64,
                            accumulator_width: FloatScalarWidth::F64,
                            rule: FloatSumRule::DefinedHalvingTree {
                                partials: 4,
                                accumulator_width: FloatScalarWidth::F64,
                            },
                            term_rounds_before_sum: false,
                            helper_callee: None,
                        });
                }
                let plan = prove_host_float_enclosure(
                    &dyadic_problem,
                    &dyadic_desc,
                    &dyadic_safety,
                    &contract,
                    split_depth,
                    direction,
                )
                .expect("dyadic plan");

                assert!(matches!(
                    plan.limits.family,
                    AdmittedFloatFamily::ExactScaledDyadicBinary64 { input_scale_exp: 4, .. }
                ));
                assert_eq!(plan.limits.table_construction_error_units, 0);
                assert_eq!(plan.limits.summation_error_units, 0);
                assert_eq!(plan.limits.conversion_error_units, 0);
                assert_eq!(plan.limits.bound_evaluation_error_units, 0);

                for point in enumerate_points(dyadic_desc.extents()) {
                    let direct = evaluate_direct_host_score(&dyadic_problem, &point, &contract).expect("direct");
                    let EnclosureOutcome::Enclosed(interval) = plan.enclose_point(&point) else {
                        panic!("expected enclosed dyadic point");
                    };
                    assert!(interval.is_zero_width());
                    assert_eq!(interval.lo.to_bits(), direct.to_bits());
                }

                for prefix in enumerate_points(&dyadic_desc.extents()[..split_depth]) {
                    let (exact_min, exact_max) =
                        direct_prefix_extrema(&dyadic_problem, &contract, &prefix, &|_| true).expect("completions");
                    let EnclosureOutcome::Enclosed(interval) = plan.enclose_prefix(&prefix) else {
                        panic!("expected enclosed dyadic prefix");
                    };
                    match direction {
                        ExtremumDirection::Min => assert!(interval.lo <= exact_min),
                        ExtremumDirection::Max => assert!(interval.hi >= exact_max),
                    }
                }
            }
        }
    }

    // Also verify pre-factored dyadic table path agrees bit-for-bit on a rank-2 fixture.
    let pf_desc = make_descriptor(30, &[2, 2], SpacePredicateExpr::bool(true));
    let pf_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: vec![0, 1],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("pf layout");
    let pf_input = FloatFactorTableInput {
        layout: pf_layout,
        constant: 0.25,
        unary_cells: BTreeMap::from([(0, vec![0.5, -1.25]), (1, vec![0.375, 0.75])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.125, -0.25, 0.5, -0.625])]),
        provenance: vec![TermProvenance { expr_id: HirId(700), helper_callee: None }],
    };
    let pf_contract = make_host_contract(ExtremumDirection::Min, false);
    let pf_plan =
        prove_prefactored_float_enclosure(&pf_input, &pf_desc, &dyadic_safety, &pf_contract, 1, ExtremumDirection::Min)
            .expect("prefactored plan");
    for &(p0, p1, expected) in &[(0_u64, 0_u64, 1.25_f64), (0, 1, 1.25), (1, 0, -0.125), (1, 1, -0.875)] {
        assert_eq!(
            pf_plan.enclose_point(&[p0, p1]),
            EnclosureOutcome::Enclosed(FloatInterval { lo: expected, hi: expected })
        );
    }
    assert_eq!(
        pf_plan.enclose_prefix(&[1]),
        EnclosureOutcome::Enclosed(FloatInterval { lo: -0.875, hi: -0.875 })
    );
}

#[test]
fn space_opt_5_2_declines_narrow_rounding_subnormals_cancellation_nonfinite_and_scaling_overflow() {
    let desc = make_descriptor(40, &[2, 2], SpacePredicateExpr::bool(true));
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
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

    // 1) Narrow intermediate store / return store / narrow arithmetic / narrow term width.
    let mut narrow_store_contract = make_host_contract(ExtremumDirection::Min, false);
    narrow_store_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::IntermediateStore {
            expr_id: HirId(1),
            binding_def_id: None,
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(
            &valid_problem,
            &desc,
            &safety,
            &narrow_store_contract,
            1,
            ExtremumDirection::Min,
        ),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    let mut narrow_ret_contract = make_host_contract(ExtremumDirection::Min, false);
    narrow_ret_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::ReturnStore {
            expr_id: HirId(2),
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &narrow_ret_contract, 1, ExtremumDirection::Min,),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    let mut narrow_arith_contract = make_host_contract(ExtremumDirection::Min, false);
    narrow_arith_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::ArithmeticOp {
            expr_id: HirId(3),
            op: FloatArithOp::Add,
            eval_width: FloatScalarWidth::F32,
            rounds_after_op: true,
            contraction: FloatContractionPolicy::ExplicitFmaOnly,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(
            &valid_problem,
            &desc,
            &safety,
            &narrow_arith_contract,
            1,
            ExtremumDirection::Min,
        ),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    let mut narrow_term_contract = make_host_contract(ExtremumDirection::Min, false);
    narrow_term_contract.term_width = FloatScalarWidth::F32;
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &narrow_term_contract, 1, ExtremumDirection::Min,),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    // 2) Subnormal inputs.
    let base_contract = make_host_contract(ExtremumDirection::Min, false);
    let subnormal_bits = FloatAffineRowProblem {
        axis_values: vec![vec![f64::from_bits(1), 1.0], vec![0.0, 1.0]],
        ..valid_problem.clone()
    };
    assert_eq!(
        prove_host_float_enclosure(&subnormal_bits, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::SubnormalNotAdmitted)
    );

    let subnormal_sci = FloatAffineRowProblem {
        axis_values: vec![vec![0.0, 1.0], vec![0.0, 1.0]],
        scalar_constant: 1.0e-310,
        rows: valid_problem.rows.clone(),
    };
    assert_eq!(
        prove_host_float_enclosure(&subnormal_sci, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::SubnormalNotAdmitted)
    );

    // 3) Catastrophic cancellation / intermediate > 2^53.
    let cancel_problem = FloatAffineRowProblem {
        axis_values: vec![vec![5.0e15, 5.0e15], vec![1.0, 2.0]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow {
            weight: 1.0,
            constant: 5.0e15,
            axis_coeffs: vec![(0, 1.0), (1, 1.0), (0, -1.0)],
            provenance: None,
        }],
    };
    assert_eq!(
        prove_host_float_enclosure(&cancel_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded)
    );

    let large_sq_problem = FloatAffineRowProblem {
        axis_values: vec![vec![0.0, f64::from_bits((1023 + 30) << 52)], vec![0.0, 1.0]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow { weight: 1.0, constant: 0.0, axis_coeffs: vec![(0, 1.0)], provenance: None }],
    };
    assert_eq!(
        prove_host_float_enclosure(&large_sq_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded)
    );

    // 4) Nonfinite inputs (NaN, +inf, -inf).
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut nf_problem = valid_problem.clone();
        nf_problem.rows[0].weight = nonfinite;
        assert_eq!(
            prove_host_float_enclosure(&nf_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
            Err(FloatEnclosureDecline::NonFiniteInput)
        );
    }

    // 5) Scaling overflow / non-dyadic inputs (0.1, 1/3, 2^-25, extreme exponent spread 2^40 & 2^-20).
    for non_dyadic in [0.1_f64, 1.0_f64 / 3.0_f64, 2.0_f64.powi(-25)] {
        let mut nd_problem = valid_problem.clone();
        nd_problem.axis_values[0][0] = non_dyadic;
        assert_eq!(
            prove_host_float_enclosure(&nd_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
            Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)
        );
    }
    let spread_problem = FloatAffineRowProblem {
        axis_values: vec![vec![2.0_f64.powi(40), 2.0_f64.powi(-20)], vec![0.0, 1.0]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow {
            weight: 1.0,
            constant: 0.0,
            axis_coeffs: vec![(0, 1.0), (1, 1.0)],
            provenance: None,
        }],
    };
    assert_eq!(
        prove_host_float_enclosure(&spread_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)
    );

    // 6) Device target, policy float, unsupported op, masked holes, and Unknown never prunes.
    let mut device_contract = make_host_contract(ExtremumDirection::Min, false);
    device_contract.policy.target = FloatTargetKind::DeviceKir { target_id: Some("metal".to_owned()) };
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &device_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::DeviceFloatDeferred)
    );

    let mut policy_contract = make_host_contract(ExtremumDirection::Min, false);
    policy_contract.policy.widening = FloatWideningMode::PolicyFloatUnwidened(FloatPolicy::Trapping);
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &policy_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::UnsupportedPolicy)
    );

    let mut unsupported_contract = make_host_contract(ExtremumDirection::Min, false);
    unsupported_contract
        .unsupported_ops
        .push(FloatUnsupportedOp {
            expr_id: HirId(99),
            kind: FloatUnsupportedOpKind::TranscendentalOrMathMethod,
            provenance: TermProvenance { expr_id: HirId(99), helper_callee: None },
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &unsupported_contract, 1, ExtremumDirection::Min,),
        Err(FloatEnclosureDecline::UnsupportedContractOp)
    );

    let mut narrow_operand_contract = make_host_contract(ExtremumDirection::Min, false);
    narrow_operand_contract
        .operand_widths
        .push(FloatOperandRecord {
            expr_id: HirId(55),
            kind: FloatOperandKind::SpaceAxis,
            width: FloatScalarWidth::F32,
            policy: None,
            ranged: false,
            provenance: TermProvenance { expr_id: HirId(55), helper_callee: None },
        });
    assert_eq!(
        prove_host_float_enclosure(
            &valid_problem,
            &desc,
            &safety,
            &narrow_operand_contract,
            1,
            ExtremumDirection::Min,
        ),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    // Constrained hole descriptor: GuardedByMaskOnly declines, SpeculatableUnconditionally admits.
    let eq0 = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
    };
    let eq1 = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(1)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
    };
    let hole_desc = make_descriptor(
        60,
        &[2, 2],
        SpacePredicateExpr::not(SpacePredicateExpr::conjunction([eq0, eq1])),
    );
    let masked_safety = simple_safety(ReuseLegality::GuardedByMaskOnly { guarded_exprs: vec![HirId(7)] }, false);
    assert_eq!(
        prove_host_float_enclosure(
            &valid_problem,
            &hole_desc,
            &masked_safety,
            &base_contract,
            1,
            ExtremumDirection::Min
        ),
        Err(FloatEnclosureDecline::MaskedReadRequiresGuard)
    );
    let hole_plan =
        prove_host_float_enclosure(&valid_problem, &hole_desc, &safety, &base_contract, 1, ExtremumDirection::Min)
            .expect("total read on hole space admitted");
    let hole_legal = |pt: &[u64]| !(pt[0] == 0 && pt[1] == 1);
    let (hole_min, _) =
        direct_prefix_extrema(&valid_problem, &base_contract, &[0], &hole_legal).expect("surviving completion");
    let EnclosureOutcome::Enclosed(hole_iv) = hole_plan.enclose_prefix(&[0]) else {
        panic!("expected enclosed hole prefix");
    };
    assert!(hole_iv.lo <= hole_min);

    // Unknown outcomes never prune.
    let oob_point = hole_plan.enclose_point(&[99, 0]);
    assert!(matches!(oob_point, EnclosureOutcome::Unknown(_)));
    assert_eq!(
        decide_float_prefix_pruning(&oob_point, Some(-1000.0), ExtremumDirection::Min),
        FloatPruneDecision::UnknownKeep
    );
    let oob_prefix = hole_plan.enclose_prefix(&[0, 1]);
    assert!(matches!(oob_prefix, EnclosureOutcome::Unknown(_)));
    assert_eq!(
        decide_float_prefix_pruning(&oob_prefix, Some(1000.0), ExtremumDirection::Max),
        FloatPruneDecision::UnknownKeep
    );

    // 7) DefinedHalvingTree { partials: 2 } cancellation decline on pre-factored table.
    let p52 = 2.0_f64.powi(52);
    let ht_desc = make_descriptor(70, &[1, 1, 1, 1, 1], SpacePredicateExpr::bool(true));
    let ht_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![1, 1, 1, 1, 1],
        present_unary_axes: vec![0, 1, 2, 3, 4],
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("ht layout");
    let ht_input = FloatFactorTableInput {
        layout: ht_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([
            (0, vec![p52 + 1.0]),
            (1, vec![-p52]),
            (2, vec![p52]),
            (3, vec![-p52]),
            (4, vec![p52]),
        ]),
        pair_cells: BTreeMap::new(),
        provenance: Vec::new(),
    };
    let mut ht_contract = make_host_contract(ExtremumDirection::Min, false);
    ht_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::InnerSum {
            expr_id: HirId(701),
            term_width: FloatScalarWidth::F64,
            accumulator_width: FloatScalarWidth::F64,
            rule: FloatSumRule::DefinedHalvingTree { partials: 2, accumulator_width: FloatScalarWidth::F64 },
            term_rounds_before_sum: false,
            helper_callee: None,
        });
    assert_eq!(
        prove_prefactored_float_enclosure(&ht_input, &ht_desc, &safety, &ht_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded)
    );

    // 8) Malformed / non-canonical pre-factored layouts decline cleanly.
    let pf2_desc = make_descriptor(75, &[2, 2], SpacePredicateExpr::bool(true));
    let pf2_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: vec![0],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("pf2 layout");

    let mut non_canonical_layout = pf2_layout.clone();
    let orig_pair = non_canonical_layout.pairs.remove(&(0, 1)).expect("pair");
    non_canonical_layout
        .pairs
        .insert((1, 0), PairFactorSlice { left_axis: 1, right_axis: 0, ..orig_pair });
    let non_canonical_input = FloatFactorTableInput {
        layout: non_canonical_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 0.0])]),
        pair_cells: BTreeMap::from([((1, 0), vec![0.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    assert_eq!(
        prove_prefactored_float_enclosure(
            &non_canonical_input,
            &pf2_desc,
            &safety,
            &base_contract,
            1,
            ExtremumDirection::Min
        ),
        Err(FloatEnclosureDecline::LayoutMismatch)
    );

    let mut truncated_unary_layout = pf2_layout.clone();
    if let Some(u0) = truncated_unary_layout.unary.get_mut(&0) {
        u0.slice.len_cells = 1;
    }
    let truncated_unary_input = FloatFactorTableInput {
        layout: truncated_unary_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0, 0.0, 0.0])]),
        provenance: Vec::new(),
    };
    assert_eq!(
        prove_prefactored_float_enclosure(
            &truncated_unary_input,
            &pf2_desc,
            &safety,
            &base_contract,
            1,
            ExtremumDirection::Min
        ),
        Err(FloatEnclosureDecline::LayoutMismatch)
    );

    let mut truncated_pair_layout = pf2_layout;
    if let Some(p01) = truncated_pair_layout.pairs.get_mut(&(0, 1)) {
        p01.slice.len_cells = 2;
    }
    let truncated_pair_input = FloatFactorTableInput {
        layout: truncated_pair_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(0, vec![0.0, 0.0])]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.0, 0.0])]),
        provenance: Vec::new(),
    };
    assert_eq!(
        prove_prefactored_float_enclosure(
            &truncated_pair_input,
            &pf2_desc,
            &safety,
            &base_contract,
            1,
            ExtremumDirection::Min
        ),
        Err(FloatEnclosureDecline::LayoutMismatch)
    );

    // 9) -2^127 does not bypass MAX_EXACT_BINARY64_U128.
    let neg_pow127 = -2.0_f64.powi(127);
    let mut weight_127_problem = valid_problem.clone();
    weight_127_problem.rows[0].weight = neg_pow127;
    assert_eq!(
        prove_host_float_enclosure(&weight_127_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded)
    );
    let mut coeff_127_problem = valid_problem.clone();
    coeff_127_problem.rows[0].axis_coeffs[0].1 = neg_pow127;
    assert_eq!(
        prove_host_float_enclosure(&coeff_127_problem, &desc, &safety, &base_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded)
    );

    // 10) Contract validation gaps: conflicting InnerSum, narrow inner accumulator, oversized partials,
    //     exceptional risks, Div/Mod ops, BackendAllowed contraction, unrounded_host_widened comparison.
    let mut conflicting_sum = make_host_contract(ExtremumDirection::Min, false);
    conflicting_sum
        .rounding_boundaries
        .push(FloatRoundingBoundary::InnerSum {
            expr_id: HirId(801),
            term_width: FloatScalarWidth::F64,
            accumulator_width: FloatScalarWidth::F64,
            rule: FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F64 },
            term_rounds_before_sum: false,
            helper_callee: None,
        });
    conflicting_sum
        .rounding_boundaries
        .push(FloatRoundingBoundary::InnerSum {
            expr_id: HirId(802),
            term_width: FloatScalarWidth::F64,
            accumulator_width: FloatScalarWidth::F64,
            rule: FloatSumRule::ExactDyadicF64Once,
            term_rounds_before_sum: false,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &conflicting_sum, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::UnsupportedPolicy)
    );

    let mut narrow_inner_acc = make_host_contract(ExtremumDirection::Min, false);
    narrow_inner_acc
        .rounding_boundaries
        .push(FloatRoundingBoundary::InnerSum {
            expr_id: HirId(803),
            term_width: FloatScalarWidth::F64,
            accumulator_width: FloatScalarWidth::F64,
            rule: FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
            term_rounds_before_sum: false,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &narrow_inner_acc, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    let mut huge_partials = make_host_contract(ExtremumDirection::Min, false);
    huge_partials
        .rounding_boundaries
        .push(FloatRoundingBoundary::InnerSum {
            expr_id: HirId(804),
            term_width: FloatScalarWidth::F64,
            accumulator_width: FloatScalarWidth::F64,
            rule: FloatSumRule::DefinedHalvingTree { partials: 1 << 30, accumulator_width: FloatScalarWidth::F64 },
            term_rounds_before_sum: false,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &huge_partials, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::UnsupportedPolicy)
    );

    for (risk_kind, expected_decline) in [
        (
            FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate,
            FloatEnclosureDecline::UnsupportedPolicy,
        ),
        (
            FloatExceptionalRiskKind::DivisionOrMod,
            FloatEnclosureDecline::UnsupportedPolicy,
        ),
        (
            FloatExceptionalRiskKind::PotentialSubnormalOrUnderflow,
            FloatEnclosureDecline::SubnormalNotAdmitted,
        ),
    ] {
        let mut risk_contract = make_host_contract(ExtremumDirection::Min, false);
        risk_contract
            .exceptional_value_risks
            .push(FloatExceptionalRisk {
                expr_id: HirId(805),
                kind: risk_kind,
                provenance: TermProvenance { expr_id: HirId(805), helper_callee: None },
            });
        assert_eq!(
            prove_host_float_enclosure(&valid_problem, &desc, &safety, &risk_contract, 1, ExtremumDirection::Min),
            Err(expected_decline)
        );
    }

    let mut div_op_contract = make_host_contract(ExtremumDirection::Min, false);
    div_op_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::ArithmeticOp {
            expr_id: HirId(806),
            op: FloatArithOp::Div,
            eval_width: FloatScalarWidth::F64,
            rounds_after_op: true,
            contraction: FloatContractionPolicy::ExplicitFmaOnly,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &div_op_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::UnsupportedContractOp)
    );

    let mut fma_contract = make_host_contract(ExtremumDirection::Min, false);
    fma_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::ArithmeticOp {
            expr_id: HirId(807),
            op: FloatArithOp::Mul,
            eval_width: FloatScalarWidth::F64,
            rounds_after_op: true,
            contraction: FloatContractionPolicy::BackendAllowed,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(&valid_problem, &desc, &safety, &fma_contract, 1, ExtremumDirection::Min),
        Err(FloatEnclosureDecline::UnsupportedPolicy)
    );

    let mut unrounded_cmp_contract = make_host_contract(ExtremumDirection::Min, false);
    unrounded_cmp_contract
        .rounding_boundaries
        .push(FloatRoundingBoundary::ComparisonBoundary {
            expr_id: HirId(808),
            compared_width: FloatScalarWidth::F64,
            unrounded_host_widened: true,
            helper_callee: None,
        });
    assert_eq!(
        prove_host_float_enclosure(
            &valid_problem,
            &desc,
            &safety,
            &unrounded_cmp_contract,
            1,
            ExtremumDirection::Min
        ),
        Err(FloatEnclosureDecline::NarrowIntermediateRounding)
    );

    // 11) evaluate_direct_host_score validates nonfinite scalar_constant, weight, constant, and coeffs.
    let mut bad_sc = valid_problem.clone();
    bad_sc.scalar_constant = f64::NAN;
    assert_eq!(
        evaluate_direct_host_score(&bad_sc, &[0, 0], &base_contract),
        Err(FloatEnclosureDecline::NonFiniteInput)
    );
    let mut bad_w = valid_problem.clone();
    bad_w.rows[0].weight = f64::INFINITY;
    assert_eq!(
        evaluate_direct_host_score(&bad_w, &[0, 0], &base_contract),
        Err(FloatEnclosureDecline::NonFiniteInput)
    );
    let mut bad_c = valid_problem.clone();
    bad_c.rows[0].constant = f64::NEG_INFINITY;
    assert_eq!(
        evaluate_direct_host_score(&bad_c, &[0, 0], &base_contract),
        Err(FloatEnclosureDecline::NonFiniteInput)
    );
    let mut bad_coeff = valid_problem;
    bad_coeff.rows[0].axis_coeffs[0].1 = f64::NAN;
    assert_eq!(
        evaluate_direct_host_score(&bad_coeff, &[0, 0], &base_contract),
        Err(FloatEnclosureDecline::NonFiniteInput)
    );
}

fn exact_f64_compare_to_scaled_i128(f: f64, value: i128, scale_exp: u16) -> std::cmp::Ordering {
    assert!(f.is_finite() && (f == 0.0 || !f.is_subnormal()));
    if f == 0.0 {
        return 0_i128.cmp(&value);
    }
    let bits = f.to_bits();
    let f_neg = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let f_exp2 = raw_exp - 52;
    let rhs_exp2 = -i32::from(scale_exp);
    let min_exp2 = f_exp2.min(rhs_exp2);

    let f_shift = u64::try_from(f_exp2 - min_exp2).expect("non-negative shift");
    let rhs_shift = u64::try_from(rhs_exp2 - min_exp2).expect("non-negative shift");

    let mut f_mag = Magnus::from_u64(mant).shl(f_shift).expect("shift");
    if f_neg {
        f_mag = -&f_mag;
    }
    let rhs_mag = Magnus::from_i128(value).shl(rhs_shift).expect("shift");
    f_mag.cmp(&rhs_mag)
}

#[test]
fn space_opt_5_2_near_ties_representable_boundaries_and_outward_interval_soundness() {
    // 1) Near-ties on either side of representable binary64 boundaries.
    for v in [-3.75_f64, 0.0_f64, 1.0_f64, 2.25_f64, 248.0_f64] {
        let below = FloatInterval::exact(v.next_down()).expect("below");
        let equal = FloatInterval::exact(v).expect("equal");
        let above = FloatInterval::exact(v.next_up()).expect("above");
        let straddle = FloatInterval::new(v.next_down(), v.next_up()).expect("straddle");

        // Min: strict pruning ONLY when enclosure.lo > incumbent.
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(below), Some(v), ExtremumDirection::Min),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(equal), Some(v), ExtremumDirection::Min),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(straddle), Some(v), ExtremumDirection::Min),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(above), Some(v), ExtremumDirection::Min),
            FloatPruneDecision::EliminateStrict
        );

        // Max: strict pruning ONLY when enclosure.hi < incumbent.
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(above), Some(v), ExtremumDirection::Max),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(equal), Some(v), ExtremumDirection::Max),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(straddle), Some(v), ExtremumDirection::Max),
            FloatPruneDecision::Keep
        );
        assert_eq!(
            decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(below), Some(v), ExtremumDirection::Max),
            FloatPruneDecision::EliminateStrict
        );

        // NaN, nonfinite, and absent incumbents never prune.
        for bad_incumbent in [None, Some(f64::NAN), Some(f64::INFINITY), Some(f64::NEG_INFINITY)] {
            assert_ne!(
                decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(above), bad_incumbent, ExtremumDirection::Min),
                FloatPruneDecision::EliminateStrict
            );
            assert_ne!(
                decide_float_prefix_pruning(&EnclosureOutcome::Enclosed(below), bad_incumbent, ExtremumDirection::Max),
                FloatPruneDecision::EliminateStrict
            );
        }
    }

    // Signed zero boundary never prunes.
    let pos_zero = EnclosureOutcome::Enclosed(FloatInterval { lo: 0.0, hi: 0.0 });
    assert_eq!(
        decide_float_prefix_pruning(&pos_zero, Some(-0.0), ExtremumDirection::Min),
        FloatPruneDecision::Keep
    );
    assert_eq!(
        decide_float_prefix_pruning(&pos_zero, Some(-0.0), ExtremumDirection::Max),
        FloatPruneDecision::Keep
    );

    // 2) Exact >53-bit outward_from_scaled_i128 tightness and mathematical containment.
    let inexact_cases = [
        ((1_i128 << 53) + 1, 0_u16),
        (-(1_i128 << 53) - 1, 0_u16),
        ((1_i128 << 53) + 3, 2_u16),
        ((1_i128 << 60) + 3, 4_u16),
        (-(1_i128 << 60) - 3, 4_u16),
        ((1_i128 << 100) + 7, 20_u16),
        (i128::MAX, 16_u16),
        (i128::MIN + 1, 16_u16),
    ];
    for (value, scale_exp) in inexact_cases {
        let iv = outward_from_scaled_i128(value, scale_exp).expect("normal outward interval");
        assert!(iv.lo < iv.hi, "expected non-zero width for ({value}, {scale_exp})");
        assert_eq!(iv.lo.next_up(), iv.hi, "expected tight 1-ULP bracket");
        assert_eq!(
            exact_f64_compare_to_scaled_i128(iv.lo, value, scale_exp),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            exact_f64_compare_to_scaled_i128(iv.hi, value, scale_exp),
            std::cmp::Ordering::Greater
        );
    }

    // Exact >53-bit integers whose trailing zeros leave <=53 significant bits remain zero-width!
    let exact_wide = ((1_i128 << 52) + 3) << 10;
    let exact_iv = outward_from_scaled_i128(exact_wide, 4).expect("exact shifted interval");
    assert!(exact_iv.is_zero_width());
    assert_eq!(
        exact_f64_compare_to_scaled_i128(exact_iv.lo, exact_wide, 4),
        std::cmp::Ordering::Equal
    );

    // Subnormal underflow returns None cleanly.
    assert_eq!(outward_from_scaled_i128(1, 1023), None);
    assert_eq!(outward_from_scaled_i128(-1, 1023), None);

    // Outward interval arithmetic: exact zero cancellation does not leak subnormals, inexact rounds outward.
    let a = FloatInterval::exact(1.0).expect("a");
    let neg_a = FloatInterval::exact(-1.0).expect("neg_a");
    assert_eq!(outward_add(a, neg_a), Some(FloatInterval { lo: 0.0, hi: 0.0 }));
    assert_eq!(outward_sub(a, a), Some(FloatInterval { lo: 0.0, hi: 0.0 }));

    let tiny_eps = FloatInterval::exact(1.0 + 2.0_f64.powi(-30)).expect("tiny_eps");
    let prod = outward_mul(tiny_eps, tiny_eps).expect("outward mul");
    assert!(prod.lo < prod.hi);
    assert!(prod.contains((1.0 + 2.0_f64.powi(-30)) * (1.0 + 2.0_f64.powi(-30))));

    // FMA underflow regression near 2^-1022: must NOT falsely return zero-width [p, p].
    let fma_x1 = FloatInterval::exact(2.0_f64.powi(-511) * (1.0 + 2.0_f64.powi(-52))).expect("fma_x1");
    let fma_p1 = outward_mul(fma_x1, fma_x1).expect("fma_p1");
    assert!(fma_p1.lo < fma_p1.hi);
    assert_eq!(fma_p1.lo.next_up().next_up(), fma_p1.hi);
    assert!(fma_p1.contains(fma_x1.lo * fma_x1.lo));

    let fma_x2 = FloatInterval::exact(2.0_f64.powi(-511) * (1.5 + 2.0_f64.powi(-52))).expect("fma_x2");
    let fma_y2 = FloatInterval::exact(2.0_f64.powi(-511) * (1.5 - 2.0_f64.powi(-52))).expect("fma_y2");
    let fma_p2 = outward_mul(fma_x2, fma_y2).expect("fma_p2");
    assert!(fma_p2.lo < fma_p2.hi);
    assert_eq!(fma_p2.lo.next_up().next_up(), fma_p2.hi);
    assert!(fma_p2.contains(fma_x2.lo * fma_y2.lo));

    // Defensive pruning guard on malformed FloatInterval.
    let malformed_nan = EnclosureOutcome::Enclosed(FloatInterval { lo: f64::NAN, hi: 1.0 });
    assert_eq!(
        decide_float_prefix_pruning(&malformed_nan, Some(0.0), ExtremumDirection::Min),
        FloatPruneDecision::UnknownKeep
    );
    let malformed_inv = EnclosureOutcome::Enclosed(FloatInterval { lo: 5.0, hi: 2.0 });
    assert_eq!(
        decide_float_prefix_pruning(&malformed_inv, Some(10.0), ExtremumDirection::Max),
        FloatPruneDecision::UnknownKeep
    );

    // End-to-end outward conversion (conversion_error_units == 1) when direct intermediates fit <= 2^53
    // while factored / prefix-bound intermediates exceed 2^53: 5.0 * (x_0 - x_1)^2 on [2^25, 2^25 + 3, 2^26 + 1].
    let p25 = 2.0_f64.powi(25);
    let p26 = 2.0_f64.powi(26);
    let outward_desc = make_descriptor(90, &[3, 3], SpacePredicateExpr::bool(true));
    let outward_safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let outward_problem = FloatAffineRowProblem {
        axis_values: vec![vec![p25, p25 + 3.0, p26 + 1.0], vec![p25, p25 + 3.0, p26 + 1.0]],
        scalar_constant: 0.0,
        rows: vec![FloatAffineRow {
            weight: 5.0,
            constant: 0.0,
            axis_coeffs: vec![(0, 1.0), (1, -1.0)],
            provenance: None,
        }],
    };
    let outward_contract = make_host_contract(ExtremumDirection::Max, false);
    let outward_plan = prove_host_float_enclosure(
        &outward_problem,
        &outward_desc,
        &outward_safety,
        &outward_contract,
        0,
        ExtremumDirection::Max,
    )
    .expect("outward 1-ULP plan");
    assert_eq!(outward_plan.limits.conversion_error_units, 1);
    assert!(outward_plan.limits.max_direct_intermediate_abs <= (1_i128 << 53));
    assert!(outward_plan.limits.max_factored_intermediate_abs > (1_i128 << 53));
    let EnclosureOutcome::Enclosed(outward_prefix_iv) = outward_plan.enclose_prefix(&[]) else {
        panic!("expected enclosed outward prefix");
    };
    assert!(outward_prefix_iv.lo < outward_prefix_iv.hi);
    assert_eq!(outward_prefix_iv.lo.next_up(), outward_prefix_iv.hi);
    let (_, exact_max_outward) =
        direct_prefix_extrema(&outward_problem, &outward_contract, &[], &|_| true).expect("direct max");
    assert!(outward_prefix_iv.hi >= exact_max_outward);
}
