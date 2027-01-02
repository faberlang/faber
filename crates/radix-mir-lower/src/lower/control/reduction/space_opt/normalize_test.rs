use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::safety::{
    ReuseLegality, SafetyDeclineReason, SafetyInputFacts, SpaceSafetyReport,
};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirLiteral, HirLocal, HirLocalSize, HirParam, HirParamMode, HirReductionOp, HirSpaceMethod, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpaceMethodSpec, SpacePredicateExpr, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct DialsNormFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    i32_ty: TypeId,
    u8_ty: TypeId,
    inf_ty: TypeId,
    mod_i64_ty: TypeId,
    sat_i64_ty: TypeId,
    float_ty: TypeId,
    tensor_ty: TypeId,
    a_id: DefId,
    b_id: DefId,
    c_id: DefId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DialsNormFixture {
    fn new(methods: Vec<SpaceMethodSpec>) -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let mod_i64_ty = types.intern(Type::ModularWord(NumericWidth::I64));
        let sat_i64_ty = types.intern(Type::SaturatingWord(NumericWidth::I64));
        let float_ty = types.primitive(Primitive::Float);
        let d2 = types.intern_index(IndexExpr::Literal(2));
        let shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
        let tensor_ty = types.tensor_with_shape(int_ty, shape);

        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let c_id = DefId(USER_DEF_ID_BASE + 4);
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let c_sym = Symbol(12);

        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: a_id,
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(1),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: b_id,
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(3),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: c_id,
                    origin: None,
                    name: c_sym,
                    order: 2,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods,
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        Self {
            types,
            space_def_id,
            space_ty,
            point_ty,
            int_ty,
            i32_ty,
            u8_ty,
            inf_ty,
            mod_i64_ty,
            sat_i64_ty,
            float_ty,
            tensor_ty,
            a_id,
            b_id,
            c_id,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(1000),
        }
    }

    fn hir_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression { id: self.hir_id(), kind, ty, span: Span::default() }
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), Some(ty))
    }

    fn int_lit(&self, value: u64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn big_int_lit(&self, digits: &str) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::BigInt(digits.into())), Some(self.inf_ty))
    }

    fn float_lit(&self, value: f64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Float(value)), Some(self.float_ty))
    }

    fn point_field(&self, point_def: DefId, field_sym: Symbol) -> HirExpression {
        let point = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(self.int_ty))
    }

    fn neg(&self, inner: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)), Some(ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn add(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.bin(HirBinOp::Add, lhs, rhs, self.int_ty)
    }

    fn sub(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.bin(HirBinOp::Sub, lhs, rhs, self.int_ty)
    }

    fn mul(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.bin(HirBinOp::Mul, lhs, rhs, self.int_ty)
    }

    fn call(&self, fn_def: DefId, args: Vec<HirExpression>, ret_ty: TypeId) -> HirExpression {
        let callee = self.expr(HirExpressionKind::Path(fn_def), None);
        let call_args = args
            .into_iter()
            .map(|expr| HirCallArg { name: None, spread: false, marker: None, expr, span: Span::default() })
            .collect();
        self.expr(
            HirExpressionKind::Call(Box::new(callee), Vec::new(), call_args, None),
            Some(ret_ty),
        )
    }

    fn method_call(&self, receiver: HirExpression, method_sym: Symbol, ret_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::MethodCall(Box::new(receiver), method_sym, Vec::new(), Vec::new(), None),
            Some(ret_ty),
        )
    }

    fn local_stmt(&self, def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression) -> HirStatement {
        HirStatement {
            id: self.hir_id(),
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
        HirStatement { id: self.hir_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn reduction_shell(&self, op: HirReductionOp, source: &HirExpression, result_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Reduction {
                op,
                source: Box::new(source.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        )
    }
}

fn make_pure_function(
    name: Symbol,
    params: Vec<(DefId, Symbol, TypeId)>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|(def_id, p_name, ty)| HirParam {
                def_id,
                name: p_name,
                ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::default(),
            })
            .collect(),
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    }
}

fn build_dials_score_body(fx: &DialsNormFixture, a: HirExpression, b: HirExpression, c: HirExpression) -> HirBlock {
    let u_def = DefId(300);
    let v_def = DefId(301);
    let u_expr = fx.sub(fx.add(fx.add(a.clone(), b.clone()), c.clone()), fx.int_lit(4));
    let v_expr = fx.sub(
        fx.add(fx.sub(fx.mul(fx.int_lit(2), a), b), fx.mul(fx.int_lit(2), c)),
        fx.int_lit(1),
    );
    let u_stmt = fx.local_stmt(u_def, Symbol(300), fx.int_ty, u_expr);
    let v_stmt = fx.local_stmt(v_def, Symbol(301), fx.int_ty, v_expr);
    let u_sq = fx.mul(fx.path(u_def, fx.int_ty), fx.path(u_def, fx.int_ty));
    let v_sq = fx.mul(fx.path(v_def, fx.int_ty), fx.path(v_def, fx.int_ty));
    let ret = fx.return_stmt(fx.add(u_sq, v_sq));
    HirBlock::simple(vec![u_stmt, v_stmt, ret], None, Span::default())
}

fn analyze_and_normalize<'a>(
    builder: &FunctionBuilder<'a>,
    reduction: ReductionExpr<'a>,
    budget: NormalizeBudget,
) -> Result<NormalizedQuadratic, NormalizeDecline> {
    let candidate = builder
        .discover_space_extremum_candidate(reduction)
        .expect("expected eligible space extremum candidate");
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
        .expect("expected dependency analysis to succeed");
    let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, &SafetyInputFacts::default());
    builder.normalize_space_extremum_quadratic(&candidate, reduction, &safety, budget)
}

#[test]
fn space_opt_2_1_dials_normalizes_to_exact_factors_and_matches_all_18_scores() {
    let method_def = DefId(USER_DEF_ID_BASE + 50);
    let method_sym = Symbol(50);
    let fx = DialsNormFixture::new(vec![SpaceMethodSpec {
        def_id: method_def,
        origin: None,
        name: method_sym,
        order: 0,
        return_ty: TypeId(0),
        axis_deps: vec![
            DefId(USER_DEF_ID_BASE + 2),
            DefId(USER_DEF_ID_BASE + 3),
            DefId(USER_DEF_ID_BASE + 4),
        ],
        size_bindings: Vec::new(),
    }]);

    let score_fn_id = DefId(250);
    let p_a = DefId(251);
    let p_b = DefId(252);
    let p_c = DefId(253);
    let score_body =
        build_dials_score_body(&fx, fx.path(p_a, fx.int_ty), fx.path(p_b, fx.int_ty), fx.path(p_c, fx.int_ty));
    let score_fn = make_pure_function(
        Symbol(250),
        vec![
            (p_a, Symbol(251), fx.int_ty),
            (p_b, Symbol(252), fx.int_ty),
            (p_c, Symbol(253), fx.int_ty),
        ],
        fx.int_ty,
        score_body,
    );

    // Space method `p.m()` implementing the same Dials score directly in axis scope.
    let space_method_body = fx.add(
        fx.mul(
            fx.sub(
                fx.add(
                    fx.add(fx.path(fx.a_id, fx.int_ty), fx.path(fx.b_id, fx.int_ty)),
                    fx.path(fx.c_id, fx.int_ty),
                ),
                fx.int_lit(4),
            ),
            fx.sub(
                fx.add(
                    fx.add(fx.path(fx.a_id, fx.int_ty), fx.path(fx.b_id, fx.int_ty)),
                    fx.path(fx.c_id, fx.int_ty),
                ),
                fx.int_lit(4),
            ),
        ),
        fx.mul(
            fx.sub(
                fx.add(
                    fx.sub(fx.mul(fx.int_lit(2), fx.path(fx.a_id, fx.int_ty)), fx.path(fx.b_id, fx.int_ty)),
                    fx.mul(fx.int_lit(2), fx.path(fx.c_id, fx.int_ty)),
                ),
                fx.int_lit(1),
            ),
            fx.sub(
                fx.add(
                    fx.sub(fx.mul(fx.int_lit(2), fx.path(fx.a_id, fx.int_ty)), fx.path(fx.b_id, fx.int_ty)),
                    fx.mul(fx.int_lit(2), fx.path(fx.c_id, fx.int_ty)),
                ),
                fx.int_lit(1),
            ),
        ),
    );
    let space_method = HirSpaceMethod {
        def_id: method_def,
        name: method_sym,
        ret_ty: fx.int_ty,
        body: space_method_body,
        annotations: Vec::new(),
        span: Span::default(),
        axis_deps: vec![fx.a_id, fx.b_id, fx.c_id],
    };

    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);

    // 1. `let p` calling `score(p.a, p.b, p.c)`
    let call_score = fx.call(
        score_fn_id,
        vec![
            fx.point_field(point_def, fx.a_sym),
            fx.point_field(point_def, fx.b_sym),
            fx.point_field(point_def, fx.c_sym),
        ],
        fx.int_ty,
    );
    let body_point = HirBlock::simple(vec![fx.return_stmt(call_score)], None, Span::default());

    // 2. Destructured `let [a, b, c]` calling `score(a, b, c)`
    let local_a = DefId(110);
    let local_b = DefId(111);
    let local_c = DefId(112);
    let prelude = vec![
        fx.local_stmt(local_a, fx.a_sym, fx.int_ty, fx.point_field(point_def, fx.a_sym)),
        fx.local_stmt(local_b, fx.b_sym, fx.int_ty, fx.point_field(point_def, fx.b_sym)),
        fx.local_stmt(local_c, fx.c_sym, fx.int_ty, fx.point_field(point_def, fx.c_sym)),
    ];
    let call_destructured = fx.call(
        score_fn_id,
        vec![
            fx.path(local_a, fx.int_ty),
            fx.path(local_b, fx.int_ty),
            fx.path(local_c, fx.int_ty),
        ],
        fx.int_ty,
    );
    let body_destructured = HirBlock::simple(vec![fx.return_stmt(call_destructured)], None, Span::default());

    // 3. Zero-arg space method `p.m()`
    let method_expr = fx.method_call(fx.path(point_def, fx.point_ty), method_sym, fx.int_ty);
    let body_method = HirBlock::simple(vec![fx.return_stmt(method_expr)], None, Span::default());

    let mut builder = FunctionBuilder::new(&fx.types);
    {
        let frozen = builder.context.frozen_mut();
        frozen.local_functions.insert(score_fn_id, &score_fn);
        frozen.space_methods.insert(method_def, &space_method);
    }

    let red_point = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_point),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let red_destructured =
        ReductionExpr { body: Some(&body_destructured), conversion: Some((prelude.as_slice(), None)), ..red_point };
    let red_method = ReductionExpr { body: Some(&body_method), ..red_point };

    let norm_point = analyze_and_normalize(&builder, red_point, NormalizeBudget::default()).unwrap();
    let norm_destr = analyze_and_normalize(&builder, red_destructured, NormalizeBudget::default()).unwrap();
    let norm_method = analyze_and_normalize(&builder, red_method, NormalizeBudget::default()).unwrap();

    for (label, norm) in [
        ("point", &norm_point),
        ("destructured", &norm_destr),
        ("method", &norm_method),
    ] {
        assert_eq!(norm.status, NormalizationStatus::Provisional, "{label}");
        assert_eq!(norm.constant, 17, "{label}");
        assert!(!norm.constant_provenance.is_empty(), "{label}");
        assert_eq!(norm.present_unary_axes(), vec![0, 1, 2], "{label}");
        assert_eq!(norm.present_pairs(), vec![(0, 1), (0, 2), (1, 2)], "{label}");
        assert_eq!(norm.factor_count(), 7, "{label}");
        assert_eq!(norm.expanded_squares, 2, "{label}");

        let ua = &norm.unary[&0];
        assert_eq!(ua.axis_def_id, fx.a_id);
        assert_eq!(ua.square_coeff, 5);
        assert_eq!(ua.linear_coeff, -12);
        assert!(!ua.provenance.is_empty());

        let ub = &norm.unary[&1];
        assert_eq!(ub.axis_def_id, fx.b_id);
        assert_eq!(ub.square_coeff, 2);
        assert_eq!(ub.linear_coeff, -6);
        assert!(!ub.provenance.is_empty());

        let uc = &norm.unary[&2];
        assert_eq!(uc.axis_def_id, fx.c_id);
        assert_eq!(uc.square_coeff, 5);
        assert_eq!(uc.linear_coeff, -12);
        assert!(!uc.provenance.is_empty());

        assert_eq!(norm.pairs.len(), 3);
        let p01 = &norm.pairs[&(0, 1)];
        assert_eq!(
            (p01.left_axis, p01.right_axis, p01.left_axis_def_id, p01.right_axis_def_id),
            (0, 1, fx.a_id, fx.b_id)
        );
        assert_eq!(p01.coeff, -2);
        assert!(!p01.provenance.is_empty());

        let p02 = &norm.pairs[&(0, 2)];
        assert_eq!(
            (p02.left_axis, p02.right_axis, p02.left_axis_def_id, p02.right_axis_def_id),
            (0, 2, fx.a_id, fx.c_id)
        );
        assert_eq!(p02.coeff, 10);
        assert!(!p02.provenance.is_empty());

        let p12 = &norm.pairs[&(1, 2)];
        assert_eq!(
            (p12.left_axis, p12.right_axis, p12.left_axis_def_id, p12.right_axis_def_id),
            (1, 2, fx.b_id, fx.c_id)
        );
        assert_eq!(p12.coeff, -2);
        assert!(!p12.provenance.is_empty());
    }

    // Helper provenance tags must include score_fn_id.
    assert!(
        norm_point
            .constant_provenance
            .iter()
            .any(|p| p.helper_callee == Some(score_fn_id))
    );
    assert!(
        norm_point.unary[&0]
            .provenance
            .iter()
            .any(|p| p.helper_callee == Some(score_fn_id))
    );
    assert!(
        norm_point.pairs[&(0, 1)]
            .provenance
            .iter()
            .any(|p| p.helper_callee == Some(score_fn_id))
    );

    // Verify all 18 Dials scores in declaration order: a in [0, 2, 1], b in [0, 1, 3], c in [0, 2].
    let expected_scores = [17, 13, 13, 5, 17, 1, 13, 49, 5, 37, 1, 25, 10, 26, 4, 16, 4, 8];
    let mut actual_scores = Vec::with_capacity(18);
    for a in [0i128, 2, 1] {
        for b in [0i128, 1, 3] {
            for c in [0i128, 2] {
                let score = norm_point.evaluate_exact(&[a, b, c]).unwrap();
                assert_eq!(norm_destr.evaluate_exact(&[a, b, c]), Some(score));
                assert_eq!(norm_method.evaluate_exact(&[a, b, c]), Some(score));
                let decomposed = norm_point.constant
                    + norm_point.evaluate_unary(0, a).unwrap()
                    + norm_point.evaluate_unary(1, b).unwrap()
                    + norm_point.evaluate_unary(2, c).unwrap()
                    + norm_point.evaluate_pair(0, 1, a, b).unwrap()
                    + norm_point.evaluate_pair(0, 2, a, c).unwrap()
                    + norm_point.evaluate_pair(1, 2, b, c).unwrap();
                assert_eq!(decomposed, score);
                actual_scores.push(score);
            }
        }
    }
    assert_eq!(actual_scores, expected_scores);

    // Rank mismatch and overflow checks on oracle evaluator.
    assert_eq!(norm_point.evaluate_exact(&[0, 0]), None);
    assert_eq!(norm_point.evaluate_pair(1, 1, 2, 2), None);
    assert_eq!(norm_point.evaluate_exact(&[i128::MAX, 0, 0]), None);
    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_2_1_sign_reversal_repeated_axis_zero_cancellation_and_permuted_order() {
    let fx = DialsNormFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
    let builder = FunctionBuilder::new(&fx.types);

    let a = || fx.point_field(point_def, fx.a_sym);
    let b = || fx.point_field(point_def, fx.b_sym);
    let c = || fx.point_field(point_def, fx.c_sym);

    let base_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &shell,
    };

    // 1. Sign reversal: -(a - b) * (a - b) = -a^2 + 2ab - b^2
    let diff = fx.sub(a(), b());
    let sign_rev_expr = fx.mul(fx.neg(diff.clone(), fx.int_ty), diff);
    let sign_rev_body = HirBlock::simple(vec![fx.return_stmt(sign_rev_expr)], None, Span::default());
    let norm_sign_rev = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&sign_rev_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert_eq!(norm_sign_rev.constant, 0);
    assert_eq!(norm_sign_rev.unary[&0].square_coeff, -1);
    assert_eq!(norm_sign_rev.unary[&0].linear_coeff, 0);
    assert_eq!(norm_sign_rev.unary[&1].square_coeff, -1);
    assert_eq!(norm_sign_rev.unary[&1].linear_coeff, 0);
    assert_eq!(norm_sign_rev.pairs[&(0, 1)].coeff, 2);
    assert_eq!(norm_sign_rev.evaluate_exact(&[2, 5, 0]), Some(-9));

    // 2. Repeated axis in one linear form: (a + a - b) * (a + a - b) = 4a^2 - 4ab + b^2
    let rep_lin = fx.sub(fx.add(a(), a()), b());
    let rep_sq = fx.mul(rep_lin.clone(), rep_lin);
    let rep_body = HirBlock::simple(vec![fx.return_stmt(rep_sq)], None, Span::default());
    let norm_rep = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&rep_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert_eq!(norm_rep.constant, 0);
    assert_eq!(norm_rep.expanded_squares, 1);
    assert_eq!((norm_rep.unary[&0].square_coeff, norm_rep.unary[&0].linear_coeff), (4, 0));
    assert_eq!((norm_rep.unary[&1].square_coeff, norm_rep.unary[&1].linear_coeff), (1, 0));
    assert_eq!(norm_rep.pairs[&(0, 1)].coeff, -4);
    assert_eq!(norm_rep.evaluate_exact(&[3, 1, 0]), Some(25));

    // 3. Zero coefficient cancellation: (a + b)^2 - (a - b)^2 = 4ab
    let apb = fx.add(a(), b());
    let amb = fx.sub(a(), b());
    let cancel_expr = fx.sub(fx.mul(apb.clone(), apb), fx.mul(amb.clone(), amb));
    let cancel_body = HirBlock::simple(vec![fx.return_stmt(cancel_expr)], None, Span::default());
    let norm_cancel = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&cancel_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert_eq!(norm_cancel.constant, 0);
    assert!(norm_cancel.unary.is_empty());
    assert_eq!(norm_cancel.pairs.len(), 1);
    assert_eq!(norm_cancel.pairs[&(0, 1)].coeff, 4);
    assert_eq!(norm_cancel.factor_count(), 2);

    // 4. Zero scaling: 0 * (a + b)^2 = 0
    let zero_scaled = fx.mul(fx.int_lit(0), fx.mul(fx.add(a(), b()), fx.add(a(), b())));
    let zero_body = HirBlock::simple(vec![fx.return_stmt(zero_scaled)], None, Span::default());
    let norm_zero = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&zero_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert_eq!(norm_zero.constant, 0);
    assert!(norm_zero.unary.is_empty());
    assert!(norm_zero.pairs.is_empty());
    assert_eq!(norm_zero.factor_count(), 1);

    // 5. Permuted order: b * a + a * b -> canonical (0, 1) pair once with coeff 2
    let perm_pair = fx.add(fx.mul(b(), a()), fx.mul(a(), b()));
    let perm_pair_body = HirBlock::simple(vec![fx.return_stmt(perm_pair)], None, Span::default());
    let norm_perm_pair = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&perm_pair_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert!(norm_perm_pair.unary.is_empty());
    assert_eq!(norm_perm_pair.pairs.len(), 1);
    assert_eq!(norm_perm_pair.pairs[&(0, 1)].coeff, 2);

    // 6. Permuted Dials addition order: (c + b + a - 4)^2 + (2*c - b + 2*a - 1)^2 matches canonical Dials exactly
    let canon_body = build_dials_score_body(&fx, a(), b(), c());
    let norm_canon = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&canon_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();

    let perm_u = fx.sub(fx.add(fx.add(c(), b()), a()), fx.int_lit(4));
    let perm_v = fx.sub(
        fx.add(fx.sub(fx.mul(fx.int_lit(2), c()), b()), fx.mul(fx.int_lit(2), a())),
        fx.int_lit(1),
    );
    let perm_dials_expr = fx.add(fx.mul(perm_u.clone(), perm_u), fx.mul(perm_v.clone(), perm_v));
    let perm_dials_body = HirBlock::simple(vec![fx.return_stmt(perm_dials_expr)], None, Span::default());
    let norm_perm_dials = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&perm_dials_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();

    assert_eq!(norm_perm_dials.constant, norm_canon.constant);
    assert_eq!(norm_perm_dials.expanded_squares, norm_canon.expanded_squares);
    assert_eq!(
        norm_perm_dials
            .unary
            .iter()
            .map(|(&k, t)| (k, t.square_coeff, t.linear_coeff))
            .collect::<Vec<_>>(),
        norm_canon
            .unary
            .iter()
            .map(|(&k, t)| (k, t.square_coeff, t.linear_coeff))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        norm_perm_dials
            .pairs
            .iter()
            .map(|(&k, t)| (k, t.coeff))
            .collect::<Vec<_>>(),
        norm_canon
            .pairs
            .iter()
            .map(|(&k, t)| (k, t.coeff))
            .collect::<Vec<_>>()
    );
    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_2_1_declines_cubic_unsafe_conversion_float_and_budget_caps_cleanly() {
    let fx = DialsNormFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell_min = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
    let shell_float = fx.reduction_shell(HirReductionOp::Min, &source, fx.float_ty);

    let a = || fx.point_field(point_def, fx.a_sym);
    let b = || fx.point_field(point_def, fx.b_sym);
    let c = || fx.point_field(point_def, fx.c_sym);

    let builder = FunctionBuilder::new(&fx.types);
    let base_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &shell_min,
    };

    // 1. Cubic a * b * c -> DegreeExceeded { lhs_degree: 2, rhs_degree: 1 }
    let cubic = fx.mul(fx.mul(a(), b()), c());
    let cubic_id = cubic.id;
    let cubic_body = HirBlock::simple(vec![fx.return_stmt(cubic)], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&cubic_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::DegreeExceeded { expr_id: cubic_id, lhs_degree: 2, rhs_degree: 1 })
    );

    // 2. Unsafe narrowing conversion (i64 -> u8) -> UnsafeConversionBoundary
    let conv_u8 = fx.expr(
        HirExpressionKind::Conversion {
            source: Box::new(a()),
            target: HirConversionTarget::Type(fx.u8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(fx.u8_ty),
    );
    let conv_u8_id = conv_u8.id;
    let conv_u8_body = HirBlock::simple(vec![fx.return_stmt(conv_u8)], None, Span::default());
    let cand_int = builder
        .discover_space_extremum_candidate(ReductionExpr { body: Some(&conv_u8_body), ..base_red })
        .unwrap();
    let deps_u8 = builder
        .analyze_space_extremum_dependencies(
            &cand_int,
            ReductionExpr { body: Some(&conv_u8_body), ..base_red },
            DependencyBudget::default(),
        )
        .unwrap();
    let safety_ok = SpaceSafetyReport {
        legality: ReuseLegality::SpeculatableUnconditionally,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty: false,
        admitted_member_count: Some(18),
    };
    let _ = deps_u8;
    assert_eq!(
        builder.normalize_space_extremum_quadratic(
            &cand_int,
            ReductionExpr { body: Some(&conv_u8_body), ..base_red },
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsafeConversionBoundary(conv_u8_id))
    );

    // Lossless widening i32 -> i64 and Widen to inf are admitted cleanly.
    let a_i32 = fx.expr(
        HirExpressionKind::Conversion {
            source: Box::new(a()),
            target: HirConversionTarget::Type(fx.int_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(fx.int_ty),
    );
    let widen_inf = fx.expr(
        HirExpressionKind::Widen { operand: Box::new(a_i32), from: fx.int_ty, to: fx.inf_ty },
        Some(fx.inf_ty),
    );
    let i32_conv_only = fx.expr(
        HirExpressionKind::Conversion {
            source: Box::new(fx.expr(HirExpressionKind::Literal(HirLiteral::Int(3)), Some(fx.i32_ty))),
            target: HirConversionTarget::Type(fx.int_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(fx.int_ty),
    );
    let lossless_sum = fx.add(
        fx.expr(
            HirExpressionKind::Conversion {
                source: Box::new(widen_inf),
                target: HirConversionTarget::Type(fx.inf_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            Some(fx.inf_ty),
        ),
        fx.expr(
            HirExpressionKind::Widen { operand: Box::new(i32_conv_only), from: fx.int_ty, to: fx.inf_ty },
            Some(fx.inf_ty),
        ),
    );
    let lossless_body = HirBlock::simple(vec![fx.return_stmt(lossless_sum)], None, Span::default());
    let norm_lossless = analyze_and_normalize(
        &builder,
        ReductionExpr { body: Some(&lossless_body), ..base_red },
        NormalizeBudget::default(),
    )
    .unwrap();
    assert_eq!(norm_lossless.constant, 3);
    assert_eq!(norm_lossless.unary[&0].linear_coeff, 1);

    // 3. ModularWord(I64) & SaturatingWord(I64) -> UnsafeConversionBoundary (both candidate term_ty & inner expr)
    let mod_expr = fx.bin(HirBinOp::Add, a(), fx.int_lit(1), fx.mod_i64_ty);
    let mod_body = HirBlock::simple(vec![fx.return_stmt(mod_expr.clone())], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&mod_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsafeConversionBoundary(shell_min.id))
    );

    let mod_inner_id = mod_expr.id;
    let mod_conv_body = HirBlock::simple(vec![fx.return_stmt(fx.add(a(), mod_expr))], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&mod_conv_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsafeConversionBoundary(mod_inner_id))
    );

    let sat_expr = fx.bin(HirBinOp::Add, a(), fx.int_lit(1), fx.sat_i64_ty);
    let sat_body = HirBlock::simple(vec![fx.return_stmt(sat_expr.clone())], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&sat_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsafeConversionBoundary(shell_min.id))
    );

    let sat_inner_id = sat_expr.id;
    let sat_conv_body = HirBlock::simple(vec![fx.return_stmt(fx.add(a(), sat_expr))], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&sat_conv_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsafeConversionBoundary(sat_inner_id))
    );

    // 4. Floating-point score (f64) -> FloatingPointNotAdmitted
    let float_body = HirBlock::simple(vec![fx.return_stmt(fx.float_lit(2.5))], None, Span::default());
    let float_red = ReductionExpr { body: Some(&float_body), expr: &shell_float, ..base_red };
    let cand_float = builder
        .discover_space_extremum_candidate(float_red)
        .unwrap();
    assert_eq!(
        builder.normalize_space_extremum_quadratic(&cand_float, float_red, &safety_ok, NormalizeBudget::default()),
        Err(NormalizeDecline::FloatingPointNotAdmitted(shell_float.id))
    );

    // 5. Unsupported operations: Div, unknown call, Index, non-constant external capture
    let div_expr = fx.bin(HirBinOp::Div, a(), fx.int_lit(2), fx.int_ty);
    let div_id = div_expr.id;
    let div_body = HirBlock::simple(vec![fx.return_stmt(div_expr)], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&div_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsupportedOperation(div_id))
    );

    let idx_expr = fx.expr(
        HirExpressionKind::Index(Box::new(fx.path(DefId(400), fx.tensor_ty)), Box::new(a())),
        Some(fx.int_ty),
    );
    let idx_expr_id = idx_expr.id;
    let idx_body = HirBlock::simple(vec![fx.return_stmt(idx_expr)], None, Span::default());
    let cand_idx = builder
        .discover_space_extremum_candidate(ReductionExpr { body: Some(&idx_body), ..base_red })
        .unwrap();
    assert_eq!(
        builder.normalize_space_extremum_quadratic(
            &cand_idx,
            ReductionExpr { body: Some(&idx_body), ..base_red },
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsupportedOperation(idx_expr_id))
    );

    let ext_capture = fx.path(DefId(401), fx.int_ty);
    let ext_capture_id = ext_capture.id;
    let ext_body = HirBlock::simple(vec![fx.return_stmt(fx.add(a(), ext_capture))], None, Span::default());
    let cand_ext = builder
        .discover_space_extremum_candidate(ReductionExpr { body: Some(&ext_body), ..base_red })
        .unwrap();
    assert_eq!(
        builder.normalize_space_extremum_quadratic(
            &cand_ext,
            ReductionExpr { body: Some(&ext_body), ..base_red },
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::UnsupportedOperation(ext_capture_id))
    );

    // 6. Coefficient overflow -> CoefficientOverflow
    let huge = fx.big_int_lit("170141183460469231731687303715884105727");
    let ov_expr = fx.bin(HirBinOp::Mul, huge.clone(), huge, fx.inf_ty);
    let ov_id = ov_expr.id;
    let ov_body = HirBlock::simple(vec![fx.return_stmt(ov_expr)], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&ov_body), ..base_red },
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::CoefficientOverflow(ov_id))
    );

    // 7. Budget caps: Nodes=2, Terms=2 (and pre-mul Terms=4 on 4-term affine square), Factors=2, ExprDepth=2, CallDepth=0
    let dials_body = build_dials_score_body(&fx, a(), b(), c());
    assert!(matches!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&dials_body), ..base_red },
            NormalizeBudget { max_nodes: 2, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { kind: NormalizeBudgetKind::Nodes, .. })
    ));

    let affine4 = fx.sub(fx.add(fx.add(a(), b()), c()), fx.int_lit(4));
    let sq4 = fx.mul(affine4.clone(), affine4);
    let sq4_id = sq4.id;
    let sq4_body = HirBlock::simple(vec![fx.return_stmt(sq4)], None, Span::default());
    assert!(matches!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&sq4_body), ..base_red },
            NormalizeBudget { max_terms: 2, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { kind: NormalizeBudgetKind::Terms, .. })
    ));
    // Pre-multiplication check catches 4 * 4 = 16 > 4 BEFORE multiplying!
    assert_eq!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&sq4_body), ..base_red },
            NormalizeBudget { max_terms: 4, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { expr_id: sq4_id, kind: NormalizeBudgetKind::Terms })
    );

    assert!(matches!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&dials_body), ..base_red },
            NormalizeBudget { max_factors: 2, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { kind: NormalizeBudgetKind::Factors, .. })
    ));

    assert!(matches!(
        analyze_and_normalize(
            &builder,
            ReductionExpr { body: Some(&dials_body), ..base_red },
            NormalizeBudget { max_expr_depth: 2, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { kind: NormalizeBudgetKind::ExprDepth, .. })
    ));

    let leaf_fn_id = DefId(402);
    let leaf_param = DefId(403);
    let leaf_fn = make_pure_function(
        Symbol(402),
        vec![(leaf_param, Symbol(403), fx.int_ty)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fx.path(leaf_param, fx.int_ty))], None, Span::default()),
    );
    let mut call_builder = FunctionBuilder::new(&fx.types);
    call_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(leaf_fn_id, &leaf_fn);
    let call_leaf = fx.call(leaf_fn_id, vec![a()], fx.int_ty);
    let call_leaf_id = call_leaf.id;
    let call_leaf_body = HirBlock::simple(vec![fx.return_stmt(call_leaf)], None, Span::default());
    assert_eq!(
        analyze_and_normalize(
            &call_builder,
            ReductionExpr { body: Some(&call_leaf_body), ..base_red },
            NormalizeBudget { max_call_depth: 0, ..NormalizeBudget::default() },
        ),
        Err(NormalizeDecline::BudgetExceeded { expr_id: call_leaf_id, kind: NormalizeBudgetKind::CallDepth })
    );

    // Safety declined -> SafetyNotAdmitted
    let safety_declined = SpaceSafetyReport {
        legality: ReuseLegality::Declined { failing_expr: None, reason: SafetyDeclineReason::EffectfulOperation },
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty: false,
        admitted_member_count: None,
    };
    assert_eq!(
        builder.normalize_space_extremum_quadratic(
            &cand_int,
            ReductionExpr { body: Some(&dials_body), ..base_red },
            &safety_declined,
            NormalizeBudget::default(),
        ),
        Err(NormalizeDecline::SafetyNotAdmitted(SafetyDeclineReason::EffectfulOperation))
    );

    // 8. Verify ordinary lowering (`reduce via sum` and declined `reduce via min` with `a * b * c`) leaves `builder.errors` empty and MIR unchanged.
    let mut builder_a = FunctionBuilder::new(&fx.types);
    let entry_a = builder_a.fresh_block(Span::default());
    builder_a.switch_to(entry_a);
    let declined = analyze_and_normalize(
        &builder_a,
        ReductionExpr { body: Some(&cubic_body), ..base_red },
        NormalizeBudget::default(),
    );
    assert!(declined.is_err());
    assert!(builder_a.errors.is_empty());

    let sum_shell = fx.reduction_shell(HirReductionOp::Sum, &source, fx.int_ty);
    let sum_body = HirBlock::simple(vec![fx.return_stmt(a())], None, Span::default());
    let sum_red = ReductionExpr { op: HirReductionOp::Sum, body: Some(&sum_body), expr: &sum_shell, ..base_red };
    let mut builder_b = FunctionBuilder::new(&fx.types);
    let entry_b = builder_b.fresh_block(Span::default());
    builder_b.switch_to(entry_b);

    let lower_a = builder_a.lower_reduction_expr(sum_red);
    let lower_b = builder_b.lower_reduction_expr(sum_red);
    assert!(lower_a.is_some());
    assert_eq!(lower_a, lower_b);
    assert!(builder_a.errors.is_empty());
    assert_eq!(builder_a.errors, builder_b.errors);
    assert_eq!(builder_a.temps, builder_b.temps);
    assert_eq!(builder_a.storage.locals, builder_b.storage.locals);
    let blocks_a: Vec<_> = builder_a
        .blocks
        .iter()
        .map(|blk| (blk.id, &blk.statements, &blk.terminator, blk.span))
        .collect();
    let blocks_b: Vec<_> = builder_b
        .blocks
        .iter()
        .map(|blk| (blk.id, &blk.statements, &blk.terminator, blk.span))
        .collect();
    assert_eq!(blocks_a, blocks_b);
}
