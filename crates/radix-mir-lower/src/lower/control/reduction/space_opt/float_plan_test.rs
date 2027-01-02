//! Unit tests for host floating-point whole-space planning (`#3098`), covering
//! both determinism modes, source evaluation-order dyadic proof guards, coordinate
//! binder declines, and safe fallback cases.

use super::super::ReductionExpr;
use super::candidate::{NumericArithmeticPolicy, SpaceExtremumCandidate};
use super::deps::DependencyBudget;
use super::float_contract::FloatDeterminismMode;
use super::float_plan::{FloatHostPlanDecline, HostFloatSpacePlan, plan_host_float_space_extremum};
use super::plan::HostPlanConfig;
use super::safety::SafetyInputFacts;
use crate::lower::FunctionBuilder;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirReductionOp, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceRef,
    TypeId, TypeTable, USER_DEF_ID_BASE,
};

struct TestReductionHarness {
    types: TypeTable,
    space_def_id: DefId,
    f64_ty: TypeId,
    signed_ty: TypeId,
    point_def: DefId,
    a_sym: Symbol,
    b_sym: Symbol,
    source: HirExpression,
    binding: (DefId, Symbol),
}

impl TestReductionHarness {
    fn new(a_vals: Vec<f64>, b_vals: Vec<f64>) -> Self {
        let mut types = TypeTable::new();
        let f64_ty = types.primitive(Primitive::Float);
        let signed_ty = types.primitive(Primitive::Int);
        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: a_id,
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: f64_ty,
                    domain: SpaceAxisDomain::Values(
                        a_vals
                            .iter()
                            .map(|v| SpaceAxisValue::FloatBits(v.to_bits()))
                            .collect(),
                    ),
                    extent: types.intern_index(IndexExpr::Literal(a_vals.len() as u64)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: b_id,
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: f64_ty,
                    domain: SpaceAxisDomain::Values(
                        b_vals
                            .iter()
                            .map(|v| SpaceAxisValue::FloatBits(v.to_bits()))
                            .collect(),
                    ),
                    extent: types.intern_index(IndexExpr::Literal(b_vals.len() as u64)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: radix_types::SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let _point_ty = types.point(SpaceRef::Named(space_def_id));
        let point_def = DefId(200);
        let binding = (point_def, Symbol(200));
        let source = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(space_def_id),
            ty: Some(space_ty),
            span: Span::default(),
        };
        Self { types, space_def_id, f64_ty, signed_ty, point_def, a_sym, b_sym, source, binding }
    }

    fn point_expr(&self, id: u32) -> HirExpression {
        let point_ty = self
            .types
            .find_equal(&radix_types::Type::Point(SpaceRef::Named(self.space_def_id)));
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(self.point_def),
            ty: point_ty,
            span: Span::default(),
        }
    }

    fn field_a(&self, id: u32) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Field(Box::new(self.point_expr(id + 1000)), self.a_sym),
            ty: Some(self.f64_ty),
            span: Span::default(),
        }
    }

    fn field_b(&self, id: u32) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Field(Box::new(self.point_expr(id + 2000)), self.b_sym),
            ty: Some(self.f64_ty),
            span: Span::default(),
        }
    }

    fn lit_f64(&self, id: u32, val: f64) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Float(val)),
            ty: Some(self.f64_ty),
            span: Span::default(),
        }
    }

    fn bin(&self, id: u32, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            ty: Some(self.f64_ty),
            span: Span::default(),
        }
    }

    fn neg(&self, id: u32, inner: HirExpression) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)),
            ty: Some(self.f64_ty),
            span: Span::default(),
        }
    }

    fn plan(
        &self,
        term: HirExpression,
        coordinates: Vec<(DefId, Symbol)>,
        determinism: FloatDeterminismMode,
        config: HostPlanConfig,
    ) -> Result<HostFloatSpacePlan, FloatHostPlanDecline> {
        let body = HirBlock::simple(
            vec![HirStatement { id: HirId(900), kind: HirStatementKind::Return(Some(term)), span: Span::default() }],
            None,
            Span::default(),
        );
        let shell = HirExpression {
            id: HirId(901),
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Min,
                source: Box::new(self.source.clone()),
                lockstep: Vec::new(),
                coordinates: coordinates.clone(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some(self.binding),
                filter: None,
                body: Some(body.clone()),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            ty: Some(self.f64_ty),
            span: Span::default(),
        };
        let builder = FunctionBuilder::new(&self.types);
        let red = ReductionExpr {
            op: HirReductionOp::Min,
            source: &self.source,
            lockstep: &[],
            coordinates: &coordinates,
            group: None,
            filum: None,
            binding: Some(&self.binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };
        let cand: SpaceExtremumCandidate = builder
            .discover_space_extremum_candidate(red)
            .expect("candidate");
        assert!(matches!(
            cand.arithmetic_policy.term_policy,
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), .. }
        ));
        let desc = SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered")
            .expect("concrete");
        let deps = builder
            .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
            .expect("deps");
        let safety = builder.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        plan_host_float_space_extremum(&builder, &cand, red, &desc, &safety, determinism, config)
    }
}

fn quadratic_sum(h: &TestReductionHarness, lit_const: f64) -> HirExpression {
    let diff = h.bin(10, HirBinOp::Sub, h.field_a(11), h.lit_f64(12, lit_const));
    let u_sq = h.bin(13, HirBinOp::Mul, diff.clone(), diff);
    let fb = h.field_b(14);
    let v_sq = h.bin(15, HirBinOp::Mul, fb.clone(), fb);
    h.bin(16, HirBinOp::Add, u_sq, v_sq)
}

#[test]
fn space_opt_5_5_host_float_plan_supports_bounded_and_deterministic_and_declines_cleanly() {
    let a = vec![0.125, 0.25, 0.375, 0.5];
    let b = vec![0.0, 0.25, 0.5, 1.0];
    let h = TestReductionHarness::new(a.clone(), b.clone());
    let term = quadratic_sum(&h, 0.3125);

    let plan_bounded = h
        .plan(
            term.clone(),
            Vec::new(),
            FloatDeterminismMode::Bounded,
            HostPlanConfig::default(),
        )
        .expect("bounded plan");
    let plan_det = h
        .plan(
            term.clone(),
            Vec::new(),
            FloatDeterminismMode::Deterministic,
            HostPlanConfig::default(),
        )
        .expect("deterministic plan");

    assert_eq!(plan_bounded.split_depth, 1);
    assert_eq!(plan_det.split_depth, 1);
    assert_eq!(plan_bounded.screen.as_ref().map(|s| s.scale.scale_exp()), Some(0));
    assert_eq!(plan_det.screen.as_ref().map(|s| s.scale.scale_exp()), Some(0));

    let budget_err = h
        .plan(
            term,
            Vec::new(),
            FloatDeterminismMode::Deterministic,
            HostPlanConfig { max_scratch_bytes: 8, bounded_counters: None },
        )
        .expect_err("tiny scratch budget must decline");
    assert!(matches!(budget_err, FloatHostPlanDecline::ScratchBudgetExceeded { .. }));

    let h_small = TestReductionHarness::new(vec![0.0, 0.5], vec![0.0, 0.5]);
    assert_eq!(
        h_small
            .plan(
                quadratic_sum(&h_small, 0.25),
                Vec::new(),
                FloatDeterminismMode::Bounded,
                HostPlanConfig::default(),
            )
            .expect_err("2x2 below threshold"),
        FloatHostPlanDecline::BelowSplitThreshold
    );

    assert_eq!(
        h.plan(
            quadratic_sum(&h, 0.1),
            Vec::new(),
            FloatDeterminismMode::Deterministic,
            HostPlanConfig::default(),
        )
        .expect_err("0.1 non-dyadic"),
        FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
    );

    assert_eq!(
        h.plan(
            quadratic_sum(&h, f64::NAN),
            Vec::new(),
            FloatDeterminismMode::Deterministic,
            HostPlanConfig::default(),
        )
        .expect_err("NaN non-finite"),
        FloatHostPlanDecline::NonFiniteOrSubnormal
    );

    let diff = h.bin(20, HirBinOp::Sub, h.field_a(21), h.lit_f64(22, 0.25));
    let u_sq = h.bin(23, HirBinOp::Mul, diff.clone(), diff);
    let cubic = h.bin(24, HirBinOp::Mul, u_sq, h.field_b(25));
    assert_eq!(
        h.plan(cubic, Vec::new(), FloatDeterminismMode::Bounded, HostPlanConfig::default())
            .expect_err("cubic unsupported"),
        FloatHostPlanDecline::UnsupportedExpression
    );
}

#[test]
fn space_opt_5_5_ast_order_rejects_constant_cancellation_reordering_distributivity_and_quad_flattening() {
    let two_53 = (1_u64 << 53) as f64;
    let two_52 = (1_u64 << 52) as f64;
    let two_51 = (1_u64 << 51) as f64;
    let two_50 = (1_u64 << 50) as f64;
    let two_26 = (1_u64 << 26) as f64;

    // 1. Constant cancellation: ((2^53 + p.a) - 2^53)^2 + p.b^2
    let h_const = TestReductionHarness::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0]);
    let added = h_const.bin(100, HirBinOp::Add, h_const.lit_f64(101, two_53), h_const.field_a(102));
    let cancelled = h_const.bin(103, HirBinOp::Sub, added, h_const.lit_f64(104, two_53));
    let u_sq = h_const.bin(105, HirBinOp::Mul, cancelled.clone(), cancelled);
    let v_sq = h_const.bin(106, HirBinOp::Mul, h_const.field_b(107), h_const.field_b(108));
    let const_cancel_term = h_const.bin(109, HirBinOp::Add, u_sq, v_sq);
    assert_eq!(
        h_const
            .plan(
                const_cancel_term,
                Vec::new(),
                FloatDeterminismMode::Bounded,
                HostPlanConfig::default(),
            )
            .expect_err("constant cancellation hiding 2^53+3 rounding must decline"),
        FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
    );

    // 2. Term reordering: u = (p.a + p.b) - 2^53 with p.a, p.b near 2^52
    // Canonical `-2^53 + p.a + p.b` fits <= 2^53, while `(p.a + p.b)` rounds above 2^53 first.
    let near_52 = vec![two_52 - 1.0, two_52, two_52 + 1.0, two_52 + 2.0];
    let h_reorder = TestReductionHarness::new(near_52.clone(), near_52);
    let sum_ab = h_reorder.bin(200, HirBinOp::Add, h_reorder.field_a(201), h_reorder.field_b(202));
    let u_reord = h_reorder.bin(203, HirBinOp::Sub, sum_ab, h_reorder.lit_f64(204, two_53));
    let v_reord = h_reorder.bin(205, HirBinOp::Sub, h_reorder.field_b(206), h_reorder.lit_f64(207, two_52));
    let reorder_term = h_reorder.bin(
        208,
        HirBinOp::Add,
        h_reorder.bin(209, HirBinOp::Mul, u_reord.clone(), u_reord),
        h_reorder.bin(210, HirBinOp::Mul, v_reord.clone(), v_reord),
    );
    assert_eq!(
        h_reorder
            .plan(
                reorder_term,
                Vec::new(),
                FloatDeterminismMode::Bounded,
                HostPlanConfig::default()
            )
            .expect_err("term reordering hiding (p.a + p.b) > 2^53 must decline"),
        FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
    );

    // 3. Scalar distributivity: s = 0.25 * (p.a + p.b) - 2^51 hides `p.a + p.b > 2^53`.
    let sum_dist = h_reorder.bin(300, HirBinOp::Add, h_reorder.field_a(301), h_reorder.field_b(302));
    let scaled_dist = h_reorder.bin(303, HirBinOp::Mul, h_reorder.lit_f64(304, 0.25), sum_dist);
    let s_dist = h_reorder.bin(305, HirBinOp::Sub, scaled_dist, h_reorder.lit_f64(306, two_51));
    let v_dist_scaled = h_reorder.bin(307, HirBinOp::Mul, h_reorder.lit_f64(308, 0.25), h_reorder.field_b(309));
    let v_dist = h_reorder.bin(310, HirBinOp::Sub, v_dist_scaled, h_reorder.lit_f64(311, two_50));
    let dist_term = h_reorder.bin(
        312,
        HirBinOp::Add,
        h_reorder.bin(313, HirBinOp::Mul, s_dist.clone(), s_dist),
        h_reorder.bin(314, HirBinOp::Mul, v_dist.clone(), v_dist),
    );
    assert_eq!(
        h_reorder
            .plan(dist_term, Vec::new(), FloatDeterminismMode::Bounded, HostPlanConfig::default())
            .expect_err("scalar distributivity hiding (p.a + p.b) > 2^53 must decline"),
        FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
    );

    // 4. Right-associated QuadSum flattening: -(v*v) + (u*u + w*w) with u = 2^26+1, v = w = 2^26
    // Flattened left-to-right sum stays <= 2^53, while `(u*u + w*w)` exceeds 2^53 and rounds.
    let h_quad = TestReductionHarness::new(
        vec![two_26, two_26 + 1.0, two_26 + 2.0, two_26 + 3.0],
        vec![two_26, two_26 + 1.0, two_26 + 2.0, two_26 + 3.0],
    );
    let u_q = h_quad.field_a(400);
    let v_q = h_quad.field_b(401);
    let w_q = h_quad.lit_f64(402, two_26);
    let u_q_sq = h_quad.bin(403, HirBinOp::Mul, u_q.clone(), u_q);
    let v_q_sq = h_quad.bin(404, HirBinOp::Mul, v_q.clone(), v_q);
    let w_q_sq = h_quad.bin(405, HirBinOp::Mul, w_q.clone(), w_q);
    let neg_v_sq = h_quad.neg(406, v_q_sq);
    let rhs_sum = h_quad.bin(407, HirBinOp::Add, u_q_sq, w_q_sq);
    let quad_term = h_quad.bin(408, HirBinOp::Add, neg_v_sq, rhs_sum);
    assert_eq!(
        h_quad
            .plan(quad_term, Vec::new(), FloatDeterminismMode::Bounded, HostPlanConfig::default())
            .expect_err("right-associated QuadSum overflow (u*u + w*w) > 2^53 must decline"),
        FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
    );
}

#[test]
fn space_opt_5_5_coordinate_binder_reference_and_arity_mismatch_decline() {
    let h = TestReductionHarness::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0]);
    let ia = DefId(301);
    let ib = DefId(302);
    let coords = vec![(ia, Symbol(301)), (ib, Symbol(302))];

    // Even if typed f64 in synthetic HIR, coordinate binders are unsupported in float_plan.
    let coord_f64 =
        HirExpression { id: HirId(500), kind: HirExpressionKind::Path(ia), ty: Some(h.f64_ty), span: Span::default() };
    let coord_sq = h.bin(501, HirBinOp::Mul, coord_f64.clone(), coord_f64);
    let b_sq = h.bin(502, HirBinOp::Mul, h.field_b(503), h.field_b(504));
    let term_using_coord = h.bin(505, HirBinOp::Add, coord_sq, b_sq);
    assert_eq!(
        h.plan(
            term_using_coord,
            coords,
            FloatDeterminismMode::Bounded,
            HostPlanConfig::default()
        )
        .expect_err("referencing coordinate binder must decline"),
        FloatHostPlanDecline::UnsupportedExpression
    );

    // Non-f64 signed coordinate path also declines.
    let coord_signed = HirExpression {
        id: HirId(510),
        kind: HirExpressionKind::Path(ia),
        ty: Some(h.signed_ty),
        span: Span::default(),
    };
    let coord_signed_sq = h.bin(511, HirBinOp::Mul, coord_signed.clone(), coord_signed);
    assert_eq!(
        h.plan(
            coord_signed_sq,
            vec![(ia, Symbol(301)), (ib, Symbol(302))],
            FloatDeterminismMode::Bounded,
            HostPlanConfig::default(),
        )
        .expect_err("signed coordinate binder reference must decline"),
        FloatHostPlanDecline::UnsupportedExpression
    );

    // Mismatched coordinate binder count declines cleanly matching float_refine validation.
    let mismatched_coords = vec![(ia, Symbol(301))];
    let valid_term = quadratic_sum(&h, 0.5);
    assert!(matches!(
        h.plan(
            valid_term,
            mismatched_coords,
            FloatDeterminismMode::Bounded,
            HostPlanConfig::default()
        ),
        Err(FloatHostPlanDecline::UnsupportedContract(_))
    ));
}
