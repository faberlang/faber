use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::{
    ExtremumDirection, NanOrderingPolicy, SpaceComparisonPolicy, TieBreakPolicy,
};
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
    prove_normalized_quadratic_ranges,
};
use crate::lower::control::reduction::space_opt::safety::SafetyInputFacts;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    DensePosition, IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;
use std::collections::BTreeMap;

struct DialsSeedFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DialsSeedFixture {
    fn new(predicate: SpacePredicateExpr) -> Self {
        Self::with_axes(
            vec![
                (
                    DefId(USER_DEF_ID_BASE + 2),
                    Symbol(10),
                    SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(1),
                    ]),
                    3,
                ),
                (
                    DefId(USER_DEF_ID_BASE + 3),
                    Symbol(11),
                    SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(3),
                    ]),
                    3,
                ),
                (
                    DefId(USER_DEF_ID_BASE + 4),
                    Symbol(12),
                    SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    2,
                ),
            ],
            predicate,
        )
    }

    fn with_axes(axes_spec: Vec<(DefId, Symbol, SpaceAxisDomain, u64)>, predicate: SpacePredicateExpr) -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_sym = axes_spec.first().map_or(Symbol(10), |a| a.1);
        let b_sym = axes_spec.get(1).map_or(Symbol(11), |a| a.1);
        let c_sym = axes_spec.get(2).map_or(Symbol(12), |a| a.1);

        let axes = axes_spec
            .into_iter()
            .enumerate()
            .map(|(order, (def_id, name, domain, extent))| SpaceAxisSpec {
                def_id,
                origin: None,
                name,
                order: order as u32,
                ty: int_ty,
                domain,
                extent: types.intern_index(IndexExpr::Literal(extent)),
                requires_runtime_uniqueness_check: false,
            })
            .collect();

        let spec = SpaceDomainSpec { space_def_id, type_param_names: Vec::new(), axes, methods: Vec::new(), predicate };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        Self { types, space_def_id, space_ty, point_ty, int_ty, a_sym, b_sym, c_sym, next_hir_id: Cell::new(1) }
    }

    fn alloc_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Path(def_id),
            ty: Some(ty),
            span: Span::default(),
        }
    }

    fn point_field(&self, point_def: DefId, sym: Symbol) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Field(Box::new(self.path(point_def, self.point_ty)), sym),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn int_lit(&self, value: u64) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn binary(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn local_stmt(&self, def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression) -> HirStatement {
        HirStatement {
            id: self.alloc_id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: Some(init),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        }
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.alloc_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn dials_bundle(
        &self,
    ) -> (
        SpaceLoweringDescriptor,
        FactorTableLayout,
        Vec<i128>,
        IntegerRangeProof,
        NormalizedQuadratic,
    ) {
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = self.path(self.space_def_id, self.space_ty);
        let shell = HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::ArgMin,
                source: Box::new(source.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some(binding),
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            ty: Some(self.point_ty),
            span: Span::default(),
        };

        let a = self.point_field(point_def, self.a_sym);
        let b = self.point_field(point_def, self.b_sym);
        let c = self.point_field(point_def, self.c_sym);
        let u_def = DefId(300);
        let v_def = DefId(301);
        let u_expr = self.binary(
            HirBinOp::Sub,
            self.binary(HirBinOp::Add, self.binary(HirBinOp::Add, a.clone(), b.clone()), c.clone()),
            self.int_lit(4),
        );
        let v_expr = self.binary(
            HirBinOp::Sub,
            self.binary(
                HirBinOp::Add,
                self.binary(HirBinOp::Sub, self.binary(HirBinOp::Mul, self.int_lit(2), a), b),
                self.binary(HirBinOp::Mul, self.int_lit(2), c),
            ),
            self.int_lit(1),
        );
        let body = HirBlock::simple(
            vec![
                self.local_stmt(u_def, Symbol(300), self.int_ty, u_expr),
                self.local_stmt(v_def, Symbol(301), self.int_ty, v_expr),
                self.return_stmt(self.binary(
                    HirBinOp::Add,
                    self.binary(HirBinOp::Mul, self.path(u_def, self.int_ty), self.path(u_def, self.int_ty)),
                    self.binary(HirBinOp::Mul, self.path(v_def, self.int_ty), self.path(v_def, self.int_ty)),
                )),
            ],
            None,
            Span::default(),
        );

        let reduction = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };
        let builder = FunctionBuilder::new(&self.types);
        let candidate = builder
            .discover_space_extremum_candidate(reduction)
            .expect("dials candidate");
        let deps = builder
            .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
            .expect("dials deps");
        let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, &SafetyInputFacts::default());
        let normalized = builder
            .normalize_space_extremum_quadratic(&candidate, reduction, &safety, NormalizeBudget::default())
            .expect("dials normalize");
        let descriptor = SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered")
            .expect("valid descriptor");
        let proof = prove_normalized_quadratic_ranges(
            &candidate,
            &descriptor,
            &safety,
            &normalized,
            ExecutionTargetContract::HostExact,
        )
        .expect("host exact proof");
        let layout = FactorTableLayout::from_normalized(&normalized, &descriptor, FactorLayoutConfig::host_i64(4096))
            .expect("dials layout");
        let cells = materialize_factor_cells(&normalized, &descriptor, &layout, &proof).expect("materialize cells");
        (descriptor, layout, cells, proof, normalized)
    }

    fn descriptor(&self) -> SpaceLoweringDescriptor {
        SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered")
            .expect("valid descriptor")
    }
}

fn axis_eq(axis: u32, val: i128) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))),
    }
}

fn comparison_policy(direction: ExtremumDirection) -> SpaceComparisonPolicy {
    SpaceComparisonPolicy {
        direction,
        tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
        nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
    }
}

fn synthetic_host_proof(table_cell_width: ProvenIntWidth, accumulator_width: ProvenIntWidth) -> IntegerRangeProof {
    let range = ExactIntRange { lo: accumulator_width.min_value(), hi: accumulator_width.max_value() };
    IntegerRangeProof {
        authorized_target: ExecutionTargetContract::HostExact,
        table_cell_width,
        accumulator_width,
        original_store_proven_equivalent: true,
        ranges: FactorIntermediateRanges {
            constant_range: ExactIntRange::singleton(0),
            unary_ranges: BTreeMap::new(),
            pair_ranges: BTreeMap::new(),
            running_total_peak: range,
            final_score_range: range,
            overall_intermediate_hull: range,
        },
        preflight: None,
    }
}

#[test]
fn space_opt_4_1_dials_first_member_single_axis_refinement_and_tied_seed_yield() {
    let fx = DialsSeedFixture::new(SpacePredicateExpr::bool(true));
    let (descriptor, layout, cells, proof, normalized) = fx.dials_bundle();
    let min_policy = comparison_policy(ExtremumDirection::Min);

    // Every point evaluated through the materialized factor cells matches NormalizedQuadratic::evaluate_exact.
    for pos in 0..descriptor.capacity() {
        let point = descriptor
            .decode_dense_position(DensePosition(pos))
            .expect("valid pos");
        let vals: Vec<i128> = point
            .coordinates
            .iter()
            .map(|c| match c {
                SpaceAxisValue::Int(v) => *v,
                other => panic!("unexpected coordinate {other:?}"),
            })
            .collect();
        let expected = normalized.evaluate_exact(&vals).expect("exact eval");
        let actual =
            evaluate_factored_point_checked(&layout, &cells, &proof, &point.axis_indices).expect("factored eval");
        assert_eq!(actual, expected, "mismatch at dense pos {pos}");
    }

    // 1. Single-axis pass disabled: seeds strictly from first member (0, 0, 0) at dense_pos = 0 scoring 17.
    let no_refine = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        min_policy,
        SeedConfig { budget: SeedBudget::default(), enable_single_axis_pass: false },
        |_| true,
    )
    .expect("seed without refinement");
    assert_eq!(no_refine.accounting.membership_probes, 1);
    assert_eq!(no_refine.accounting.rejected_membership_probes, 0);
    assert_eq!(no_refine.accounting.seed_score_evaluations, 1);
    assert_eq!(no_refine.accounting.unique_scored_count(), 1);
    assert_eq!(no_refine.accounting.unique_scored_positions, vec![DensePosition(0)]);
    assert_eq!(no_refine.accounting.single_axis_improvements, 0);
    assert!(!no_refine.accounting.budget_exhausted);
    let first_inc = no_refine.incumbent.get().expect("present first incumbent");
    assert_eq!(first_inc.dense_position, DensePosition(0));
    assert_eq!(first_inc.score, 17);
    assert_eq!(
        first_inc.coordinates,
        vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(0), SpaceAxisValue::Int(0)]
    );

    // 2. Single-axis pass enabled: improves deterministically to feasible member with score <= 17.
    let with_refine = seed_host_search(&descriptor, &layout, &cells, &proof, min_policy, SeedConfig::default(), |_| {
        true
    })
    .expect("seed with refinement");
    let refined_inc = with_refine
        .incumbent
        .get()
        .expect("present refined incumbent");
    assert!(refined_inc.score <= 17);
    assert_eq!(refined_inc.score, 4);
    assert_eq!(refined_inc.dense_position, DensePosition(14));
    assert_eq!(
        refined_inc.coordinates,
        vec![SpaceAxisValue::Int(1), SpaceAxisValue::Int(1), SpaceAxisValue::Int(0)]
    );
    assert_eq!(
        evaluate_factored_point_checked(&layout, &cells, &proof, &refined_inc.axis_indices).expect("verified"),
        refined_inc.score
    );
    assert_eq!(with_refine.accounting.membership_probes, 6);
    assert_eq!(with_refine.accounting.rejected_membership_probes, 0);
    assert_eq!(with_refine.accounting.seed_score_evaluations, 6);
    assert_eq!(with_refine.accounting.unique_scored_count(), 6);
    assert_eq!(with_refine.accounting.single_axis_improvements, 3);
    assert!(!with_refine.accounting.budget_exhausted);

    // 3. Independently verified tied seed injection: (2, 3, 0) at dense_pos 10 scores 1;
    //    offering (0, 3, 2) at dense_pos 5 scoring 1 MUST replace it, and re-offering (2, 3, 0) loses.
    let seed_10 = inject_verified_seed(&descriptor, &layout, &cells, &proof, DensePosition(10), |_| true)
        .expect("valid tied seed (2, 3, 0)");
    assert_eq!(seed_10.dense_position, DensePosition(10));
    assert_eq!(
        seed_10.coordinates,
        vec![SpaceAxisValue::Int(2), SpaceAxisValue::Int(3), SpaceAxisValue::Int(0)]
    );
    assert_eq!(seed_10.score, 1);

    let seed_5 = inject_verified_seed(&descriptor, &layout, &cells, &proof, DensePosition(5), |_| true)
        .expect("valid tied seed (0, 3, 2)");
    assert_eq!(seed_5.dense_position, DensePosition(5));
    assert_eq!(
        seed_5.coordinates,
        vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(3), SpaceAxisValue::Int(2)]
    );
    assert_eq!(seed_5.score, 1);

    let mut slot = IncumbentState::Absent;
    assert!(slot.offer(seed_10.clone(), min_policy));
    assert!(slot.offer(seed_5.clone(), min_policy));
    let winner = slot.get().expect("winner present");
    assert_eq!(winner.dense_position, DensePosition(5));
    assert_eq!(winner.coordinates, seed_5.coordinates);
    assert!(!slot.offer(seed_10, min_policy));
    assert_eq!(slot.get().expect("still (0, 3, 2)").dense_position, DensePosition(5));

    // Zero-budget edge cases: max_membership_probes == 0, max_score_evaluations == 0, max_axis_probes == 0.
    let zero_probe_res = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        min_policy,
        SeedConfig {
            budget: SeedBudget { max_membership_probes: 0, max_axis_probes: 64, max_score_evaluations: 64 },
            enable_single_axis_pass: true,
        },
        |_| true,
    )
    .expect("zero membership probe budget");
    assert_eq!(zero_probe_res.incumbent, IncumbentState::Absent);
    assert!(zero_probe_res.accounting.budget_exhausted);
    assert_eq!(zero_probe_res.accounting.membership_probes, 0);
    assert_eq!(zero_probe_res.accounting.seed_score_evaluations, 0);

    let zero_eval_res = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        min_policy,
        SeedConfig {
            budget: SeedBudget { max_membership_probes: 64, max_axis_probes: 64, max_score_evaluations: 0 },
            enable_single_axis_pass: true,
        },
        |_| true,
    )
    .expect("zero score evaluation budget");
    assert_eq!(zero_eval_res.incumbent, IncumbentState::Absent);
    assert!(zero_eval_res.accounting.budget_exhausted);
    assert_eq!(zero_eval_res.accounting.membership_probes, 0);
    assert_eq!(zero_eval_res.accounting.seed_score_evaluations, 0);

    let zero_axis_res = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        min_policy,
        SeedConfig {
            budget: SeedBudget { max_membership_probes: 64, max_axis_probes: 0, max_score_evaluations: 64 },
            enable_single_axis_pass: true,
        },
        |_| true,
    )
    .expect("zero axis probe budget");
    assert!(zero_axis_res.accounting.budget_exhausted);
    assert_eq!(zero_axis_res.accounting.membership_probes, 1);
    assert_eq!(zero_axis_res.accounting.seed_score_evaluations, 1);
    assert_eq!(zero_axis_res.accounting.single_axis_improvements, 0);
    assert_eq!(
        zero_axis_res
            .incumbent
            .get()
            .expect("phase A seed")
            .dense_position,
        DensePosition(0)
    );

    // 4. Invalid / masked / filter-rejected seed injection declines cleanly.
    assert_eq!(
        inject_verified_seed(&descriptor, &layout, &cells, &proof, DensePosition(18), |_| true),
        Err(SeedDecline::InfeasibleSeedPosition)
    );
    assert_eq!(
        inject_verified_seed(&descriptor, &layout, &cells, &proof, DensePosition(0), |_| false),
        Err(SeedDecline::InfeasibleSeedPosition)
    );

    let hole_pred =
        SpacePredicateExpr::not(SpacePredicateExpr::conjunction([axis_eq(0, 0), axis_eq(1, 0), axis_eq(2, 0)]));
    let fx_hole = DialsSeedFixture::new(hole_pred);
    let (desc_hole, layout_hole, cells_hole, proof_hole, _) = fx_hole.dials_bundle();
    assert_eq!(
        inject_verified_seed(&desc_hole, &layout_hole, &cells_hole, &proof_hole, DensePosition(0), |_| true),
        Err(SeedDecline::InfeasibleSeedPosition)
    );
}

#[test]
fn space_opt_4_1_excluded_first_member_prefix_and_empty_domains() {
    let min_policy = comparison_policy(ExtremumDirection::Min);

    // 1. Excluded first member: without (a == 0 && b == 0 && c == 0).
    let hole_first =
        SpacePredicateExpr::not(SpacePredicateExpr::conjunction([axis_eq(0, 0), axis_eq(1, 0), axis_eq(2, 0)]));
    let fx_first = DialsSeedFixture::new(hole_first);
    let (desc_first, layout_first, cells_first, proof_first, _) = fx_first.dials_bundle();
    let res_first = seed_host_search(
        &desc_first,
        &layout_first,
        &cells_first,
        &proof_first,
        min_policy,
        SeedConfig { budget: SeedBudget::default(), enable_single_axis_pass: false },
        |_| true,
    )
    .expect("excluded first member");
    assert_eq!(res_first.accounting.rejected_membership_probes, 1);
    assert_eq!(res_first.accounting.membership_probes, 2);
    assert_eq!(res_first.accounting.seed_score_evaluations, 1);
    assert_eq!(res_first.accounting.unique_scored_count(), 1);
    assert_eq!(res_first.accounting.unique_scored_positions, vec![DensePosition(1)]);
    let inc_first = res_first.incumbent.get().expect("seeded at (0, 0, 2)");
    assert_eq!(inc_first.dense_position, DensePosition(1));
    assert_eq!(inc_first.score, 13);
    assert_eq!(
        inc_first.coordinates,
        vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]
    );

    // 2. Excluded complete prefix: without (a == 0). Skips positions 0..6 and seeds from (2, 0, 0) at pos 6.
    let no_a_zero = SpacePredicateExpr::not(axis_eq(0, 0));
    let fx_prefix = DialsSeedFixture::new(no_a_zero);
    let (desc_prefix, layout_prefix, cells_prefix, proof_prefix, _) = fx_prefix.dials_bundle();

    let res_prefix_no_refine = seed_host_search(
        &desc_prefix,
        &layout_prefix,
        &cells_prefix,
        &proof_prefix,
        min_policy,
        SeedConfig { budget: SeedBudget::default(), enable_single_axis_pass: false },
        |_| true,
    )
    .expect("excluded prefix no refine");
    assert_eq!(res_prefix_no_refine.accounting.rejected_membership_probes, 6);
    assert_eq!(res_prefix_no_refine.accounting.membership_probes, 7);
    assert_eq!(res_prefix_no_refine.accounting.seed_score_evaluations, 1);
    let inc_prefix = res_prefix_no_refine
        .incumbent
        .get()
        .expect("seeded at (2, 0, 0)");
    assert_eq!(inc_prefix.dense_position, DensePosition(6));
    assert_eq!(inc_prefix.score, 13);

    let res_prefix_refine = seed_host_search(
        &desc_prefix,
        &layout_prefix,
        &cells_prefix,
        &proof_prefix,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("excluded prefix with refine");
    assert!(res_prefix_refine.incumbent.is_present());
    assert!(res_prefix_refine.accounting.rejected_membership_probes >= 6);
    for &pos in &res_prefix_refine.accounting.unique_scored_positions {
        let point = desc_prefix
            .decode_dense_position(pos)
            .expect("valid scored pos");
        assert!(point.is_member, "scored non-member at {pos:?}");
        assert_ne!(
            point.coordinates[0],
            SpaceAxisValue::Int(0),
            "scored excluded a == 0 at {pos:?}"
        );
    }

    // 3. Tiny max_membership_probes budget on masked prefix returns Absent with budget_exhausted = true and 0 evals.
    let tiny_budget = SeedConfig {
        budget: SeedBudget { max_membership_probes: 4, max_axis_probes: 64, max_score_evaluations: 64 },
        enable_single_axis_pass: true,
    };
    let res_exhausted = seed_host_search(
        &desc_prefix,
        &layout_prefix,
        &cells_prefix,
        &proof_prefix,
        min_policy,
        tiny_budget,
        |_| true,
    )
    .expect("tiny probe budget");
    assert_eq!(res_exhausted.incumbent, IncumbentState::Absent);
    assert!(res_exhausted.accounting.budget_exhausted);
    assert_eq!(res_exhausted.accounting.membership_probes, 4);
    assert_eq!(res_exhausted.accounting.rejected_membership_probes, 4);
    assert_eq!(res_exhausted.accounting.seed_score_evaluations, 0);
    assert_eq!(res_exhausted.accounting.unique_scored_count(), 0);

    // 4. Empty domains: (a) zero-extent axis (capacity == 0).
    let fx_zero = DialsSeedFixture::with_axes(
        vec![
            (DefId(USER_DEF_ID_BASE + 2), Symbol(10), SpaceAxisDomain::Values(Vec::new()), 0),
            (
                DefId(USER_DEF_ID_BASE + 3),
                Symbol(11),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0)]),
                1,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    let desc_zero = fx_zero.descriptor();
    let layout_zero = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![0, 1],
        present_unary_axes: Vec::new(),
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("zero extent layout");
    let proof_i64 = synthetic_host_proof(ProvenIntWidth::I64, ProvenIntWidth::I64);
    let res_zero = seed_host_search(
        &desc_zero,
        &layout_zero,
        &[0],
        &proof_i64,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("zero extent empty domain");
    assert_eq!(res_zero.incumbent, IncumbentState::Absent);
    assert_eq!(res_zero.accounting, SeedAccounting::default());

    // (b) is_constantly_false predicate (false constant predicate).
    let fx_false = DialsSeedFixture::new(SpacePredicateExpr::bool(false));
    let desc_false = fx_false.descriptor();
    assert!(desc_false.is_constantly_false);
    let res_false = seed_host_search(
        &desc_false,
        &layout_first,
        &cells_first,
        &proof_first,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("constantly false domain");
    assert_eq!(res_false.incumbent, IncumbentState::Absent);
    assert_eq!(res_false.accounting, SeedAccounting::default());

    // (c) predicate/filter rejecting every member (`without a == a` and `extra_filter = |_| false`).
    let impossible_pred = SpacePredicateExpr::not(SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Axis(0)),
    });
    let fx_pred_empty = DialsSeedFixture::new(impossible_pred);
    let desc_pred_empty = fx_pred_empty.descriptor();
    let res_pred_empty = seed_host_search(
        &desc_pred_empty,
        &layout_first,
        &cells_first,
        &proof_first,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("predicate rejects all");
    assert_eq!(res_pred_empty.incumbent, IncumbentState::Absent);
    assert_eq!(res_pred_empty.accounting.membership_probes, 18);
    assert_eq!(res_pred_empty.accounting.rejected_membership_probes, 18);
    assert_eq!(res_pred_empty.accounting.seed_score_evaluations, 0);
    assert_eq!(res_pred_empty.accounting.unique_scored_count(), 0);
    assert!(!res_pred_empty.accounting.budget_exhausted);

    let res_filtered_empty = seed_host_search(
        &desc_first,
        &layout_first,
        &cells_first,
        &proof_first,
        min_policy,
        SeedConfig::default(),
        |_| false,
    )
    .expect("filter rejects all");
    assert_eq!(res_filtered_empty.incumbent, IncumbentState::Absent);
    assert_eq!(res_filtered_empty.accounting.seed_score_evaluations, 0);
    assert_eq!(res_filtered_empty.accounting.unique_scored_count(), 0);
    assert!(!res_filtered_empty.accounting.budget_exhausted);
}

#[test]
fn space_opt_4_1_min_max_all_negative_extreme_signed_and_declines() {
    let min_policy = comparison_policy(ExtremumDirection::Min);
    let max_policy = comparison_policy(ExtremumDirection::Max);

    // 1. All-negative table [-90, -5] with ties: Max finds -5 (never loses to 0 sentinel),
    //    Min finds -90, and ties preserve earliest dense_position.
    let fx_neg = DialsSeedFixture::with_axes(
        vec![(
            DefId(USER_DEF_ID_BASE + 2),
            Symbol(10),
            SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(0),
                SpaceAxisValue::Int(1),
                SpaceAxisValue::Int(2),
                SpaceAxisValue::Int(3),
                SpaceAxisValue::Int(4),
            ]),
            5,
        )],
        SpacePredicateExpr::bool(true),
    );
    let desc_neg = fx_neg.descriptor();
    let layout_neg = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![5],
        present_unary_axes: vec![0],
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("neg layout");
    let proof_i64 = synthetic_host_proof(ProvenIntWidth::I64, ProvenIntWidth::I64);
    // Constant -10 + unary [-15, -80, 5, -80, 5] => scores [-25, -90, -5, -90, -5].
    let cells_neg = vec![-10, -15, -80, 5, -80, 5];

    let max_neg = seed_host_search(
        &desc_neg,
        &layout_neg,
        &cells_neg,
        &proof_i64,
        max_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("all negative max");
    let max_winner = max_neg.incumbent.get().expect("max winner");
    assert_eq!(max_winner.score, -5);
    assert_eq!(max_winner.dense_position, DensePosition(2));

    let min_neg = seed_host_search(
        &desc_neg,
        &layout_neg,
        &cells_neg,
        &proof_i64,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("all negative min");
    let min_winner = min_neg.incumbent.get().expect("min winner");
    assert_eq!(min_winner.score, -90);
    assert_eq!(min_winner.dense_position, DensePosition(1));

    // Out-of-order Max tie replacement: later tied seed (pos 4, score -5) yields to earlier tied seed (pos 2, score -5).
    let max_tie_4 = inject_verified_seed(&desc_neg, &layout_neg, &cells_neg, &proof_i64, DensePosition(4), |_| true)
        .expect("tied max pos 4");
    let max_tie_2 = inject_verified_seed(&desc_neg, &layout_neg, &cells_neg, &proof_i64, DensePosition(2), |_| true)
        .expect("tied max pos 2");
    assert_eq!(max_tie_4.score, -5);
    assert_eq!(max_tie_2.score, -5);
    let mut max_slot = IncumbentState::Absent;
    assert!(max_slot.offer(max_tie_4.clone(), max_policy));
    assert!(max_slot.offer(max_tie_2.clone(), max_policy));
    assert_eq!(max_slot.get().expect("earlier max tie").dense_position, DensePosition(2));
    assert!(!max_slot.offer(max_tie_4, max_policy));
    assert_eq!(max_slot.get().expect("still pos 2").dense_position, DensePosition(2));

    // 2. Extreme signed values: i64::MIN / i64::MAX under I64, and i128::MIN / i128::MAX under I128.
    let fx_ext = DialsSeedFixture::with_axes(
        vec![(
            DefId(USER_DEF_ID_BASE + 2),
            Symbol(10),
            SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(0),
                SpaceAxisValue::Int(1),
                SpaceAxisValue::Int(2),
                SpaceAxisValue::Int(3),
            ]),
            4,
        )],
        SpacePredicateExpr::bool(true),
    );
    let desc_ext = fx_ext.descriptor();
    let layout_ext = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![4],
        present_unary_axes: vec![0],
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i128(4096),
    })
    .expect("extreme layout");

    let cells_i64 = vec![
        0,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        i128::from(i64::MIN),
        i128::from(i64::MAX),
    ];
    let i64_min_res = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i64,
        &proof_i64,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("i64 extremes min");
    assert_eq!(i64_min_res.incumbent.get().expect("min").score, i128::from(i64::MIN));
    assert_eq!(i64_min_res.incumbent.get().expect("min").dense_position, DensePosition(1));

    let i64_max_res = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i64,
        &proof_i64,
        max_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("i64 extremes max");
    assert_eq!(i64_max_res.incumbent.get().expect("max").score, i128::from(i64::MAX));
    assert_eq!(i64_max_res.incumbent.get().expect("max").dense_position, DensePosition(0));

    // Absent never uses a sentinel: even if the only member scores i64::MAX for Min or i64::MIN for Max, it wins.
    let only_i64_max = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i64,
        &proof_i64,
        min_policy,
        SeedConfig::default(),
        |p| p.dense_position == DensePosition(0),
    )
    .expect("single i64::MAX under Min");
    assert_eq!(only_i64_max.incumbent.get().expect("winner").score, i128::from(i64::MAX));

    let only_i64_min = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i64,
        &proof_i64,
        max_policy,
        SeedConfig::default(),
        |p| p.dense_position == DensePosition(1),
    )
    .expect("single i64::MIN under Max");
    assert_eq!(only_i64_min.incumbent.get().expect("winner").score, i128::from(i64::MIN));

    let proof_i128 = synthetic_host_proof(ProvenIntWidth::I128, ProvenIntWidth::I128);
    let cells_i128 = vec![0, i128::MAX, i128::MIN, i128::MIN, i128::MAX];
    let i128_min_res = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i128,
        &proof_i128,
        min_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("i128 extremes min");
    assert_eq!(i128_min_res.incumbent.get().expect("min").score, i128::MIN);
    assert_eq!(i128_min_res.incumbent.get().expect("min").dense_position, DensePosition(1));

    let i128_max_res = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i128,
        &proof_i128,
        max_policy,
        SeedConfig::default(),
        |_| true,
    )
    .expect("i128 extremes max");
    assert_eq!(i128_max_res.incumbent.get().expect("max").score, i128::MAX);
    assert_eq!(i128_max_res.incumbent.get().expect("max").dense_position, DensePosition(0));

    let only_i128_max = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i128,
        &proof_i128,
        min_policy,
        SeedConfig::default(),
        |p| p.dense_position == DensePosition(0),
    )
    .expect("single i128::MAX under Min");
    assert_eq!(only_i128_max.incumbent.get().expect("winner").score, i128::MAX);

    let only_i128_min = seed_host_search(
        &desc_ext,
        &layout_ext,
        &cells_i128,
        &proof_i128,
        max_policy,
        SeedConfig::default(),
        |p| p.dense_position == DensePosition(1),
    )
    .expect("single i128::MIN under Max");
    assert_eq!(only_i128_min.incumbent.get().expect("winner").score, i128::MIN);

    // 3. Declines: DeviceFinite proof, mismatched cells.len(), cell outside table_cell_width,
    //    and running-sum overflow beyond accumulator_width.
    let mut device_proof = proof_i64.clone();
    device_proof.authorized_target = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };
    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &cells_i64, &device_proof, &[0]),
        Err(SeedDecline::TargetNotAuthorized)
    );
    assert_eq!(
        seed_host_search(
            &desc_ext,
            &layout_ext,
            &cells_i64,
            &device_proof,
            min_policy,
            SeedConfig::default(),
            |_| true
        ),
        Err(SeedDecline::TargetNotAuthorized)
    );

    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &[0, 1], &proof_i64, &[0]),
        Err(SeedDecline::CellCountMismatch { expected: 5, actual: 2 })
    );

    let bad_cell = i128::from(i64::MAX) + 1;
    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &[0, bad_cell, 0, 0, 0], &proof_i64, &[0]),
        Err(SeedDecline::CellValueOutOfRange { cell_index: 1, value: bad_cell, width: ProvenIntWidth::I64 })
    );

    // Running-sum overflow beyond I64 accumulator width (i64::MAX + 1) declines cleanly without panic.
    let overflow_i64_cells = vec![i128::from(i64::MAX), 1, 0, 0, 0];
    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &overflow_i64_cells, &proof_i64, &[0]),
        Err(SeedDecline::AccumulatorOverflow { width: ProvenIntWidth::I64 })
    );

    // Running-sum overflow beyond I128 accumulator width (i128::MAX + 1) declines cleanly without panic.
    let overflow_i128_cells = vec![i128::MAX, 1, 0, 0, 0];
    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &overflow_i128_cells, &proof_i128, &[0]),
        Err(SeedDecline::AccumulatorOverflow { width: ProvenIntWidth::I128 })
    );

    // Proof with original_store_proven_equivalent == false is rejected across all entrypoints.
    let fx_dials = DialsSeedFixture::new(SpacePredicateExpr::bool(true));
    let (desc_dials, layout_dials, cells_dials, proof_dials, normalized_dials) = fx_dials.dials_bundle();
    let mut unproven_store_proof = proof_dials.clone();
    unproven_store_proof.original_store_proven_equivalent = false;
    assert_eq!(
        evaluate_factored_point_checked(&layout_dials, &cells_dials, &unproven_store_proof, &[0, 0, 0]),
        Err(SeedDecline::UnprovenOriginalStoreEquivalence)
    );
    assert_eq!(
        seed_host_search(
            &desc_dials,
            &layout_dials,
            &cells_dials,
            &unproven_store_proof,
            min_policy,
            SeedConfig::default(),
            |_| true,
        ),
        Err(SeedDecline::UnprovenOriginalStoreEquivalence)
    );
    assert_eq!(
        inject_verified_seed(
            &desc_dials,
            &layout_dials,
            &cells_dials,
            &unproven_store_proof,
            DensePosition(0),
            |_| true,
        ),
        Err(SeedDecline::UnprovenOriginalStoreEquivalence)
    );
    assert_eq!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &layout_dials, &unproven_store_proof),
        Err(SeedDecline::UnprovenOriginalStoreEquivalence)
    );

    // table_cell_width > accumulator_width (including out-of-width cancelling addends I128 + I64) is rejected.
    let bad_width_proof = synthetic_host_proof(ProvenIntWidth::I128, ProvenIntWidth::I64);
    let cancelling_cells = vec![i128::from(i64::MAX) + 10, -20, 0, 0, 0];
    assert_eq!(
        evaluate_factored_point_checked(&layout_ext, &cancelling_cells, &bad_width_proof, &[0]),
        Err(SeedDecline::IncompatibleProofWidths {
            table_cell_width: ProvenIntWidth::I128,
            accumulator_width: ProvenIntWidth::I64,
        })
    );
    assert_eq!(
        seed_host_search(
            &desc_ext,
            &layout_ext,
            &cancelling_cells,
            &bad_width_proof,
            min_policy,
            SeedConfig::default(),
            |_| true,
        ),
        Err(SeedDecline::IncompatibleProofWidths {
            table_cell_width: ProvenIntWidth::I128,
            accumulator_width: ProvenIntWidth::I64,
        })
    );
    assert_eq!(
        inject_verified_seed(
            &desc_ext,
            &layout_ext,
            &cancelling_cells,
            &bad_width_proof,
            DensePosition(0),
            |_| true
        ),
        Err(SeedDecline::IncompatibleProofWidths {
            table_cell_width: ProvenIntWidth::I128,
            accumulator_width: ProvenIntWidth::I64,
        })
    );
    assert_eq!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &layout_dials, &bad_width_proof),
        Err(SeedDecline::IncompatibleProofWidths {
            table_cell_width: ProvenIntWidth::I128,
            accumulator_width: ProvenIntWidth::I64,
        })
    );

    // materialize_factor_cells rejects NormalizedQuadratic with a non-zero unary or pair absent from layout.
    let layout_missing_unary = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: desc_dials.extents().to_vec(),
        present_unary_axes: vec![0, 1],
        present_pairs: normalized_dials.present_pairs(),
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout missing unary");
    assert_eq!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &layout_missing_unary, &proof_dials),
        Err(SeedDecline::LayoutFactorMismatch)
    );

    let layout_missing_pair = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: desc_dials.extents().to_vec(),
        present_unary_axes: normalized_dials.present_unary_axes(),
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout missing pair");
    assert_eq!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &layout_missing_pair, &proof_dials),
        Err(SeedDecline::LayoutFactorMismatch)
    );

    // Manually constructed malformed FactorTableLayout declines cleanly without panicking.
    let mut malformed_layout = layout_dials.clone();
    if let Some(first_unary) = malformed_layout.unary.get(&0).copied() {
        malformed_layout.unary.insert(
            99,
            crate::lower::control::reduction::space_opt::layout::UnaryFactorSlice {
                axis_index: 99,
                extent: 1,
                slice: first_unary.slice,
            },
        );
    }
    assert!(matches!(
        evaluate_factored_point_checked(&malformed_layout, &cells_dials, &proof_dials, &[0, 0, 0]),
        Err(SeedDecline::InvalidFactorIndex(_))
    ));
    assert!(matches!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &malformed_layout, &proof_dials),
        Err(SeedDecline::InvalidFactorIndex(_))
    ));

    let mut malformed_extent_layout = layout_dials.clone();
    if let Some(slice0) = malformed_extent_layout.unary.get_mut(&0) {
        slice0.extent = 100;
    }
    assert!(matches!(
        materialize_factor_cells(&normalized_dials, &desc_dials, &malformed_extent_layout, &proof_dials),
        Err(SeedDecline::InvalidFactorIndex(_))
    ));
}
