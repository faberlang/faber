use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirLiteral, HirLocal, HirLocalSize, HirParam, HirParamMode, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceMethodSpec,
    SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;
use std::collections::BTreeSet;

struct DialsDepsFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    float_ty: TypeId,
    int_ty: TypeId,
    bool_ty: TypeId,
    tensor_ty: TypeId,
    a_id: DefId,
    b_id: DefId,
    c_id: DefId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DialsDepsFixture {
    fn new(methods: Vec<SpaceMethodSpec>) -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let float_ty = types.primitive(Primitive::Float);
        let bool_ty = types.primitive(Primitive::Bool);
        let dim = types.intern_index(IndexExpr::Literal(4));
        let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
        let tensor_ty = types.tensor_with_shape(float_ty, shape);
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
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(2),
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
            float_ty,
            int_ty,
            bool_ty,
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

    fn float_lit(&self, value: f64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Float(value)), Some(self.float_ty))
    }

    fn point_field(&self, point_def: DefId, field_sym: Symbol) -> HirExpression {
        let point = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(self.int_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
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

    fn local_stmt(&self, def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression, mutable: bool) -> HirStatement {
        HirStatement {
            id: self.hir_id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: Some(init),
                mutable,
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

    fn space_source(&self) -> HirExpression {
        self.path(self.space_def_id, self.space_ty)
    }

    fn reduction_shell(&self, op: HirReductionOp, source: &HirExpression) -> HirExpression {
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
            Some(self.float_ty),
        )
    }
}

fn make_pure_function(
    name: Symbol,
    params: Vec<(DefId, Symbol, TypeId, HirParamMode)>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|(def_id, name, ty, mode)| HirParam {
                def_id,
                name,
                ty,
                mode,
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

#[test]
fn space_opt_1_3_basic_terms_and_dials_score_helper() {
    let fx = DialsDepsFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.space_source();

    // 1. Basic arithmetic terms: constant, a, b, a * b, a * b + c.
    let term_const = fx.float_lit(1.5);
    let term_a = fx.point_field(point_def, fx.a_sym);
    let term_b = fx.point_field(point_def, fx.b_sym);
    let term_c = fx.point_field(point_def, fx.c_sym);
    let term_ab = fx.bin(HirBinOp::Mul, term_a.clone(), term_b.clone(), fx.int_ty);
    let term_abc = fx.bin(HirBinOp::Add, term_ab.clone(), term_c.clone(), fx.int_ty);

    let builder = FunctionBuilder::new(&fx.types);
    for (expr, expected_axes) in [
        (term_const, Vec::<usize>::new()),
        (term_a, vec![0]),
        (term_b, vec![1]),
        (term_ab, vec![0, 1]),
        (term_abc, vec![0, 1, 2]),
    ] {
        let body = HirBlock::simple(vec![fx.return_stmt(expr)], None, Span::default());
        let shell = fx.reduction_shell(HirReductionOp::Min, &source);
        let reduction = ReductionExpr {
            op: HirReductionOp::Min,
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
        let candidate = builder
            .discover_space_extremum_candidate(reduction)
            .unwrap();
        let deps = builder
            .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
            .unwrap();
        let expected_set: BTreeSet<usize> = expected_axes.iter().copied().collect();
        assert_eq!(deps.root_deps.axes, expected_set);
        assert!(deps.root_deps.row_vars.is_empty());
        assert!(deps.root_deps.captured_inputs.is_empty());
        assert_eq!(deps.root_deps.is_axis_invariant(), expected_set.is_empty());
    }

    // 2. Dials score(a, b, c) helper:
    //    let u = a + b + c - 4
    //    let v = 2 * a - b + 2 * c - 1
    //    return u * u + v * v
    let pa = DefId(201);
    let pb = DefId(202);
    let pc = DefId(203);
    let u_def = DefId(204);
    let v_def = DefId(205);

    let p_a = fx.path(pa, fx.int_ty);
    let p_b = fx.path(pb, fx.int_ty);
    let p_c = fx.path(pc, fx.int_ty);
    let a_plus_b = fx.bin(HirBinOp::Add, p_a.clone(), p_b.clone(), fx.int_ty);
    let abc = fx.bin(HirBinOp::Add, a_plus_b, p_c.clone(), fx.int_ty);
    let four = fx.int_lit(4);
    let u_init = fx.bin(HirBinOp::Sub, abc, four, fx.int_ty);

    let two_1 = fx.int_lit(2);
    let two_a = fx.bin(HirBinOp::Mul, two_1, p_a, fx.int_ty);
    let two_a_minus_b = fx.bin(HirBinOp::Sub, two_a, p_b, fx.int_ty);
    let two_2 = fx.int_lit(2);
    let two_c = fx.bin(HirBinOp::Mul, two_2, p_c, fx.int_ty);
    let plus_two_c = fx.bin(HirBinOp::Add, two_a_minus_b, two_c, fx.int_ty);
    let one = fx.int_lit(1);
    let v_init = fx.bin(HirBinOp::Sub, plus_two_c, one, fx.int_ty);

    let u_ref1 = fx.path(u_def, fx.int_ty);
    let u_ref2 = fx.path(u_def, fx.int_ty);
    let v_ref1 = fx.path(v_def, fx.int_ty);
    let v_ref2 = fx.path(v_def, fx.int_ty);
    let uu = fx.bin(HirBinOp::Mul, u_ref1, u_ref2, fx.int_ty);
    let vv = fx.bin(HirBinOp::Mul, v_ref1, v_ref2, fx.int_ty);
    let score_ret = fx.bin(HirBinOp::Add, uu, vv, fx.int_ty);

    let score_body = HirBlock::simple(
        vec![
            fx.local_stmt(u_def, Symbol(204), fx.int_ty, u_init, false),
            fx.local_stmt(v_def, Symbol(205), fx.int_ty, v_init, false),
            fx.return_stmt(score_ret),
        ],
        None,
        Span::default(),
    );
    let score_def = DefId(300);
    let score_fn = make_pure_function(
        Symbol(300),
        vec![
            (pa, fx.a_sym, fx.int_ty, HirParamMode::Owned),
            (pb, fx.b_sym, fx.int_ty, HirParamMode::Owned),
            (pc, fx.c_sym, fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        score_body,
    );

    let call_expr = fx.call(
        score_def,
        vec![
            fx.point_field(point_def, fx.a_sym),
            fx.point_field(point_def, fx.b_sym),
            fx.point_field(point_def, fx.c_sym),
        ],
        fx.int_ty,
    );
    let call_id = call_expr.id;
    let red_body = HirBlock::simple(vec![fx.return_stmt(call_expr)], None, Span::default());

    let filter_lhs = fx.point_field(point_def, fx.a_sym);
    let filter_rhs = fx.int_lit(0);
    let filter_expr = fx.bin(HirBinOp::Gt, filter_lhs, filter_rhs, fx.bool_ty);
    let filter_id = filter_expr.id;

    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source);
    let mut builder_with_fn = FunctionBuilder::new(&fx.types);
    builder_with_fn
        .context
        .frozen_mut()
        .local_functions
        .insert(score_def, &score_fn);

    let reduction = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: Some(&filter_expr),
        body: Some(&red_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let candidate = builder_with_fn
        .discover_space_extremum_candidate(reduction)
        .unwrap();
    let deps = builder_with_fn
        .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
        .unwrap();

    let all_three: BTreeSet<usize> = [0, 1, 2].into_iter().collect();
    assert_eq!(deps.root_deps.axes, all_three);
    assert_eq!(deps.root_deps.axis_def_ids(&candidate), vec![fx.a_id, fx.b_id, fx.c_id]);
    assert!(deps.root_deps.row_vars.is_empty());
    assert!(deps.root_deps.captured_inputs.is_empty());
    assert_eq!(deps.filter_deps.as_ref().map(|d| &d.axes), Some(&BTreeSet::from([0])));
    assert_eq!(deps.expr_deps.get(&filter_id).map(|d| &d.axes), Some(&BTreeSet::from([0])));

    let call_deps = deps.helper_calls.get(&call_id).unwrap();
    assert_eq!(call_deps.callee, score_def);
    assert_eq!(call_deps.return_deps.axes, all_three);
    assert_eq!(call_deps.local_deps.get(&u_def).map(|d| &d.axes), Some(&all_three));
    assert_eq!(call_deps.local_deps.get(&v_def).map(|d| &d.axes), Some(&all_three));

    // 3. Multi-branch return includes enclosing `if` condition axes.
    let cond = fx.bin(HirBinOp::Gt, fx.point_field(point_def, fx.a_sym), fx.int_lit(0), fx.bool_ty);
    let then_ret = fx.return_stmt(fx.point_field(point_def, fx.b_sym));
    let else_ret = fx.return_stmt(fx.point_field(point_def, fx.c_sym));
    let if_expr = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(cond),
            then_block: HirBlock::simple(vec![then_ret], None, Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![else_ret], None, Span::default())),
        },
        Some(fx.int_ty),
    );
    let branch_body = HirBlock::simple(
        vec![HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(if_expr), span: Span::default() }],
        None,
        Span::default(),
    );
    let branch_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&branch_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let branch_cand = builder_with_fn
        .discover_space_extremum_candidate(branch_red)
        .unwrap();
    let branch_deps = builder_with_fn
        .analyze_space_extremum_dependencies(&branch_cand, branch_red, DependencyBudget::default())
        .unwrap();
    assert_eq!(branch_deps.root_deps.axes, all_three);
}

#[test]
fn space_opt_1_3_row_reads_indexed_sums_and_swapped_helper_args() {
    let fx = DialsDepsFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.space_source();

    let tensor_x = DefId(400);
    let row_var = DefId(401);
    let row_range = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(0)),
            end: Box::new(fx.int_lit(4)),
            step: None,
            implied_start: true,
            descending: false,
            kind: radix_hir::HirRangeKind::Exclusive,
            step_fact: radix_hir::HirRangeStepFact::Absent,
        },
        Some(fx.int_ty),
    );

    // Inner row reduction: sum_r X[r, a]
    let x_base = fx.path(tensor_x, fx.tensor_ty);
    let r_path = fx.path(row_var, fx.int_ty);
    let a_field = fx.point_field(point_def, fx.a_sym);
    let idx_tuple = fx.expr(HirExpressionKind::Tuple(vec![r_path, a_field], None), Some(fx.int_ty));
    let read_x_ra = fx.expr(
        HirExpressionKind::Index(Box::new(x_base), Box::new(idx_tuple)),
        Some(fx.float_ty),
    );
    let read_x_ra_id = read_x_ra.id;
    let sum_body = HirBlock::simple(vec![fx.return_stmt(read_x_ra)], None, Span::default());
    let sum_expr = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(row_range.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(401))),
            filter: None,
            body: Some(sum_body),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.float_ty),
    );
    let sum_id = sum_expr.id;
    let body_1 = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());
    let shell = fx.reduction_shell(HirReductionOp::Min, &source);
    let builder = FunctionBuilder::new(&fx.types);
    let red_1 = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_1),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let cand_1 = builder.discover_space_extremum_candidate(red_1).unwrap();
    let deps_1 = builder
        .analyze_space_extremum_dependencies(&cand_1, red_1, DependencyBudget::default())
        .unwrap();

    // At X[r, a]: axes={0}, row_vars={r}, captured_inputs={X}
    let inner_read = deps_1.expr_deps.get(&read_x_ra_id).unwrap();
    assert_eq!(inner_read.axes, BTreeSet::from([0]));
    assert_eq!(inner_read.row_vars, FxHashSet::from_iter([row_var]));
    assert_eq!(inner_read.captured_inputs, FxHashSet::from_iter([tensor_x]));

    // At enclosing sum_r X[r, a]: row_vars is empty, axes={0}, captured_inputs={X}
    let sum_deps = deps_1.expr_deps.get(&sum_id).unwrap();
    assert_eq!(sum_deps.axes, BTreeSet::from([0]));
    assert!(sum_deps.row_vars.is_empty());
    assert_eq!(sum_deps.captured_inputs, FxHashSet::from_iter([tensor_x]));
    assert_eq!(deps_1.root_deps, *sum_deps);

    // Indexed read X[r, a + b]: axes={0, 1}, row_vars={r}, captured_inputs={X}
    let x_base_2 = fx.path(tensor_x, fx.tensor_ty);
    let r_path_2 = fx.path(row_var, fx.int_ty);
    let a_plus_b = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.a_sym),
        fx.point_field(point_def, fx.b_sym),
        fx.int_ty,
    );
    let idx_array = fx.expr(
        HirExpressionKind::Array(vec![HirArrayElement::Expr(r_path_2), HirArrayElement::Expr(a_plus_b)]),
        Some(fx.int_ty),
    );
    let read_x_rab = fx.expr(
        HirExpressionKind::Index(Box::new(x_base_2), Box::new(idx_array)),
        Some(fx.float_ty),
    );
    let read_x_rab_id = read_x_rab.id;
    let sum_body_2 = HirBlock::simple(vec![fx.return_stmt(read_x_rab)], None, Span::default());
    let sum_expr_2 = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(row_range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(401))),
            filter: None,
            body: Some(sum_body_2),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.float_ty),
    );
    let body_2 = HirBlock::simple(vec![fx.return_stmt(sum_expr_2)], None, Span::default());
    let red_2 = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_2),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let deps_2 = builder
        .analyze_space_extremum_dependencies(&cand_1, red_2, DependencyBudget::default())
        .unwrap();
    let inner_read_2 = deps_2.expr_deps.get(&read_x_rab_id).unwrap();
    assert_eq!(inner_read_2.axes, BTreeSet::from([0, 1]));
    assert_eq!(inner_read_2.row_vars, FxHashSet::from_iter([row_var]));
    assert_eq!(inner_read_2.captured_inputs, FxHashSet::from_iter([tensor_x]));
    assert!(deps_2.root_deps.row_vars.is_empty());
    assert_eq!(deps_2.root_deps.axes, BTreeSet::from([0, 1]));

    // Swapped helper args:
    //   weighted(x, y) { let t = x * 2; return t + y }
    //   first_only(x, y) { let t = x * 2; return t }
    let x_param = DefId(500);
    let y_param = DefId(501);
    let t_local = DefId(502);
    let t_init = fx.bin(HirBinOp::Mul, fx.path(x_param, fx.int_ty), fx.int_lit(2), fx.int_ty);
    let w_ret = fx.bin(
        HirBinOp::Add,
        fx.path(t_local, fx.int_ty),
        fx.path(y_param, fx.int_ty),
        fx.int_ty,
    );
    let w_body = HirBlock::simple(
        vec![
            fx.local_stmt(t_local, Symbol(502), fx.int_ty, t_init, false),
            fx.return_stmt(w_ret),
        ],
        None,
        Span::default(),
    );
    let weighted_def = DefId(510);
    let weighted_fn = make_pure_function(
        Symbol(510),
        vec![
            (x_param, Symbol(500), fx.int_ty, HirParamMode::Owned),
            (y_param, Symbol(501), fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        w_body,
    );

    let fx_param = DefId(520);
    let fy_param = DefId(521);
    let ft_local = DefId(522);
    let ft_init = fx.bin(HirBinOp::Mul, fx.path(fx_param, fx.int_ty), fx.int_lit(2), fx.int_ty);
    let f_ret = fx.path(ft_local, fx.int_ty);
    let f_body = HirBlock::simple(
        vec![
            fx.local_stmt(ft_local, Symbol(522), fx.int_ty, ft_init, false),
            fx.return_stmt(f_ret),
        ],
        None,
        Span::default(),
    );
    let first_only_def = DefId(530);
    let first_only_fn = make_pure_function(
        Symbol(530),
        vec![
            (fx_param, Symbol(520), fx.int_ty, HirParamMode::Owned),
            (fy_param, Symbol(521), fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        f_body,
    );

    let w_ab = fx.call(
        weighted_def,
        vec![fx.point_field(point_def, fx.a_sym), fx.point_field(point_def, fx.b_sym)],
        fx.int_ty,
    );
    let w_ab_id = w_ab.id;
    let w_ba = fx.call(
        weighted_def,
        vec![fx.point_field(point_def, fx.b_sym), fx.point_field(point_def, fx.a_sym)],
        fx.int_ty,
    );
    let w_ba_id = w_ba.id;
    let f_ab = fx.call(
        first_only_def,
        vec![fx.point_field(point_def, fx.a_sym), fx.point_field(point_def, fx.b_sym)],
        fx.int_ty,
    );
    let f_ab_id = f_ab.id;
    let f_ba = fx.call(
        first_only_def,
        vec![fx.point_field(point_def, fx.b_sym), fx.point_field(point_def, fx.a_sym)],
        fx.int_ty,
    );
    let f_ba_id = f_ba.id;

    let combined_w = fx.bin(HirBinOp::Add, w_ab, w_ba, fx.int_ty);
    let combined_f = fx.bin(HirBinOp::Add, f_ab, f_ba, fx.int_ty);
    let combined_all = fx.bin(HirBinOp::Add, combined_w, combined_f, fx.int_ty);
    let swap_body = HirBlock::simple(vec![fx.return_stmt(combined_all)], None, Span::default());

    let mut swap_builder = FunctionBuilder::new(&fx.types);
    swap_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(weighted_def, &weighted_fn);
    swap_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(first_only_def, &first_only_fn);
    let swap_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&swap_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let swap_deps = swap_builder
        .analyze_space_extremum_dependencies(&cand_1, swap_red, DependencyBudget::default())
        .unwrap();

    assert_eq!(swap_deps.helper_calls[&w_ab_id].local_deps[&t_local].axes, BTreeSet::from([0]));
    assert_eq!(swap_deps.helper_calls[&w_ba_id].local_deps[&t_local].axes, BTreeSet::from([1]));
    assert_eq!(swap_deps.helper_calls[&f_ab_id].return_deps.axes, BTreeSet::from([0]));
    assert_eq!(swap_deps.helper_calls[&f_ba_id].return_deps.axes, BTreeSet::from([1]));
}

#[test]
fn space_opt_1_3_space_method_reuses_axis_deps() {
    let a_def = DefId(USER_DEF_ID_BASE + 2);
    let b_def = DefId(USER_DEF_ID_BASE + 3);
    let method_sym = Symbol(13);
    let method_spec = SpaceMethodSpec {
        def_id: DefId(USER_DEF_ID_BASE + 20),
        origin: None,
        name: method_sym,
        order: 0,
        return_ty: TypeId(1),
        axis_deps: vec![a_def, b_def],
        size_bindings: Vec::new(),
    };
    let fx = DialsDepsFixture::new(vec![method_spec]);
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.space_source();

    let recv = fx.path(point_def, fx.point_ty);
    let method_call = fx.expr(
        HirExpressionKind::MethodCall(Box::new(recv), method_sym, Vec::new(), Vec::new(), None),
        Some(fx.int_ty),
    );
    let body = HirBlock::simple(vec![fx.return_stmt(method_call)], None, Span::default());
    let shell = fx.reduction_shell(HirReductionOp::Min, &source);
    let builder = FunctionBuilder::new(&fx.types);
    let red = ReductionExpr {
        op: HirReductionOp::Min,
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
    let cand = builder.discover_space_extremum_candidate(red).unwrap();
    let deps = builder
        .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
        .unwrap();
    assert_eq!(deps.root_deps.axes, BTreeSet::from([0, 1]));
    assert!(!deps.root_deps.axes.contains(&2));
    assert!(deps.root_deps.row_vars.is_empty());
    assert!(deps.root_deps.captured_inputs.is_empty());

    // Unknown space method declines with UnknownCall(None).
    let bad_recv = fx.path(point_def, fx.point_ty);
    let bad_call = fx.expr(
        HirExpressionKind::MethodCall(Box::new(bad_recv), Symbol(999), Vec::new(), Vec::new(), None),
        Some(fx.int_ty),
    );
    let bad_body = HirBlock::simple(vec![fx.return_stmt(bad_call)], None, Span::default());
    let bad_red = ReductionExpr { body: Some(&bad_body), ..red };
    assert_eq!(
        builder.analyze_space_extremum_dependencies(&cand, bad_red, DependencyBudget::default()),
        Err(DependencyDecline::UnknownCall(None))
    );
}

#[test]
fn space_opt_1_3_shadowing_and_repeated_helper_calls() {
    let fx = DialsDepsFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.space_source();

    // Outer destructured axis `a` (DefId(10)) vs inner local with same Symbol(10) but DefId(11) and DefId(12).
    let outer_a = DefId(10);
    let inner_b = DefId(11);
    let inner_k = DefId(12);
    let prelude = [fx.local_stmt(outer_a, fx.a_sym, fx.int_ty, fx.point_field(point_def, fx.a_sym), false)];

    let inner_block_b = {
        let stmt = fx.local_stmt(inner_b, fx.a_sym, fx.int_ty, fx.point_field(point_def, fx.b_sym), false);
        let tail = fx.path(inner_b, fx.int_ty);
        fx.expr(
            HirExpressionKind::Block(HirBlock::simple(vec![stmt], Some(Box::new(tail)), Span::default())),
            Some(fx.int_ty),
        )
    };
    let inner_block_b_id = inner_block_b.id;

    let inner_block_k = {
        let stmt = fx.local_stmt(inner_k, fx.a_sym, fx.int_ty, fx.int_lit(5), false);
        let tail = fx.path(inner_k, fx.int_ty);
        fx.expr(
            HirExpressionKind::Block(HirBlock::simple(vec![stmt], Some(Box::new(tail)), Span::default())),
            Some(fx.int_ty),
        )
    };
    let inner_block_k_id = inner_block_k.id;

    // Outer a (DefId(10)) + inner_block_b + inner_block_k
    let outer_a_read = fx.path(outer_a, fx.int_ty);
    let outer_a_read_id = outer_a_read.id;
    let sum1 = fx.bin(HirBinOp::Add, outer_a_read, inner_block_b, fx.int_ty);
    let sum2 = fx.bin(HirBinOp::Add, sum1, inner_block_k, fx.int_ty);
    let shadow_body = HirBlock::simple(vec![fx.return_stmt(sum2)], None, Span::default());

    let shell = fx.reduction_shell(HirReductionOp::Min, &source);
    let builder = FunctionBuilder::new(&fx.types);
    let shadow_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&shadow_body),
        identity: None,
        conversion: Some((&prelude, None)),
        expr: &shell,
    };
    let shadow_cand = builder
        .discover_space_extremum_candidate(shadow_red)
        .unwrap();
    let shadow_deps = builder
        .analyze_space_extremum_dependencies(&shadow_cand, shadow_red, DependencyBudget::default())
        .unwrap();

    assert_eq!(shadow_deps.expr_deps[&outer_a_read_id].axes, BTreeSet::from([0]));
    assert_eq!(shadow_deps.expr_deps[&inner_block_b_id].axes, BTreeSet::from([1]));
    assert_eq!(shadow_deps.local_deps[&inner_b].axes, BTreeSet::from([1]));
    assert!(shadow_deps.expr_deps[&inner_block_k_id].axes.is_empty());
    assert!(shadow_deps.local_deps[&inner_k].axes.is_empty());
    assert_eq!(shadow_deps.root_deps.axes, BTreeSet::from([0, 1]));

    // Repeated helper calls: sq(p.a) + sq(p.b)
    let sq_param = DefId(600);
    let sq_mul = fx.bin(
        HirBinOp::Mul,
        fx.path(sq_param, fx.int_ty),
        fx.path(sq_param, fx.int_ty),
        fx.int_ty,
    );
    let sq_body = HirBlock::simple(vec![fx.return_stmt(sq_mul)], None, Span::default());
    let sq_def = DefId(601);
    let sq_fn = make_pure_function(
        Symbol(601),
        vec![(sq_param, Symbol(600), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        sq_body,
    );

    let call1 = fx.call(sq_def, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call1_id = call1.id;
    let call2 = fx.call(sq_def, vec![fx.point_field(point_def, fx.b_sym)], fx.int_ty);
    let call2_id = call2.id;
    let sq_sum = fx.bin(HirBinOp::Add, call1, call2, fx.int_ty);
    let sq_red_body = HirBlock::simple(vec![fx.return_stmt(sq_sum)], None, Span::default());

    let mut sq_builder = FunctionBuilder::new(&fx.types);
    sq_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(sq_def, &sq_fn);
    let sq_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&sq_red_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let sq_cand = sq_builder
        .discover_space_extremum_candidate(sq_red)
        .unwrap();
    let sq_deps = sq_builder
        .analyze_space_extremum_dependencies(&sq_cand, sq_red, DependencyBudget::default())
        .unwrap();

    assert_eq!(sq_deps.helper_summaries.len(), 1);
    assert_eq!(sq_deps.helper_calls[&call1_id].return_deps.axes, BTreeSet::from([0]));
    assert_eq!(sq_deps.helper_calls[&call2_id].return_deps.axes, BTreeSet::from([1]));
    assert_eq!(sq_deps.root_deps.axes, BTreeSet::from([0, 1]));
}

#[test]
fn space_opt_1_3_conservative_declines_and_unchanged_ordinary_lowering() {
    let fx = DialsDepsFixture::new(Vec::new());
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.space_source();
    let shell = fx.reduction_shell(HirReductionOp::Min, &source);

    let baseline_body = HirBlock::simple(vec![fx.return_stmt(fx.float_lit(1.0))], None, Span::default());
    let baseline_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&baseline_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let candidate = FunctionBuilder::new(&fx.types)
        .discover_space_extremum_candidate(baseline_red)
        .unwrap();

    // 1. Unknown / unresolved call -> UnknownCall
    let unknown_id = DefId(700);
    let unknown_call = fx.call(unknown_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let unknown_body = HirBlock::simple(vec![fx.return_stmt(unknown_call)], None, Span::default());
    let mut builder = FunctionBuilder::new(&fx.types);
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&unknown_body), ..baseline_red },
            DependencyBudget::default(),
        ),
        Err(DependencyDecline::UnknownCall(Some(unknown_id)))
    );
    assert!(builder.errors.is_empty());

    // 2. Direct recursive call -> CyclicCall
    let rec_id = DefId(710);
    let rec_param = DefId(711);
    let rec_call = fx.call(rec_id, vec![fx.path(rec_param, fx.int_ty)], fx.int_ty);
    let rec_fn = make_pure_function(
        Symbol(710),
        vec![(rec_param, Symbol(711), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(rec_call)], None, Span::default()),
    );
    let call_rec = fx.call(rec_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_rec_body = HirBlock::simple(vec![fx.return_stmt(call_rec)], None, Span::default());

    // 3. Mutual recursion f -> g -> f -> CyclicCall
    let f_id = DefId(720);
    let g_id = DefId(721);
    let f_param = DefId(722);
    let g_param = DefId(723);
    let f_to_g = fx.call(g_id, vec![fx.path(f_param, fx.int_ty)], fx.int_ty);
    let g_to_f = fx.call(f_id, vec![fx.path(g_param, fx.int_ty)], fx.int_ty);
    let f_fn = make_pure_function(
        Symbol(720),
        vec![(f_param, Symbol(722), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(f_to_g)], None, Span::default()),
    );
    let g_fn = make_pure_function(
        Symbol(721),
        vec![(g_param, Symbol(723), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(g_to_f)], None, Span::default()),
    );
    let call_f = fx.call(f_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_f_body = HirBlock::simple(vec![fx.return_stmt(call_f)], None, Span::default());

    // 4. Effectful helpers: err_ty, mut param, outer assignment
    let eff_err_id = DefId(730);
    let mut eff_err_fn = make_pure_function(
        Symbol(730),
        vec![(DefId(731), Symbol(731), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fx.int_lit(1))], None, Span::default()),
    );
    eff_err_fn.err_ty = Some(fx.int_ty);
    let call_eff_err = fx.call(eff_err_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_eff_err_body = HirBlock::simple(vec![fx.return_stmt(call_eff_err)], None, Span::default());

    let eff_mut_id = DefId(740);
    let eff_mut_fn = make_pure_function(
        Symbol(740),
        vec![(DefId(741), Symbol(741), fx.int_ty, HirParamMode::Mut)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fx.int_lit(1))], None, Span::default()),
    );
    let call_eff_mut = fx.call(eff_mut_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_eff_mut_body = HirBlock::simple(vec![fx.return_stmt(call_eff_mut)], None, Span::default());

    let eff_assign_id = DefId(750);
    let outer_var = DefId(751);
    let outer_assign_expr = fx.expr(
        HirExpressionKind::Assign(Box::new(fx.path(outer_var, fx.int_ty)), Box::new(fx.int_lit(9))),
        Some(fx.int_ty),
    );
    let eff_assign_fn = make_pure_function(
        Symbol(750),
        vec![(DefId(752), Symbol(752), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(
            vec![
                HirStatement {
                    id: fx.hir_id(),
                    kind: HirStatementKind::Expr(outer_assign_expr),
                    span: Span::default(),
                },
                fx.return_stmt(fx.int_lit(1)),
            ],
            None,
            Span::default(),
        ),
    );
    let call_eff_assign = fx.call(eff_assign_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_eff_assign_body = HirBlock::simple(vec![fx.return_stmt(call_eff_assign)], None, Span::default());

    // 5. Dynamic alias: reassignment to mutable local inside reduction body
    let mut_local = DefId(760);
    let assign_stmt_expr = fx.expr(
        HirExpressionKind::Assign(
            Box::new(fx.path(mut_local, fx.int_ty)),
            Box::new(fx.point_field(point_def, fx.b_sym)),
        ),
        Some(fx.int_ty),
    );
    let dyn_alias_body = HirBlock::simple(
        vec![
            fx.local_stmt(mut_local, Symbol(760), fx.int_ty, fx.point_field(point_def, fx.a_sym), true),
            HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(assign_stmt_expr), span: Span::default() },
            fx.return_stmt(fx.path(mut_local, fx.int_ty)),
        ],
        None,
        Span::default(),
    );

    // 6. Pure helper for call-depth budget cap test
    let leaf_id = DefId(770);
    let leaf_param = DefId(771);
    let leaf_fn = make_pure_function(
        Symbol(770),
        vec![(leaf_param, Symbol(771), fx.int_ty, HirParamMode::Owned)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fx.path(leaf_param, fx.int_ty))], None, Span::default()),
    );
    let call_leaf = fx.call(leaf_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let call_leaf_body = HirBlock::simple(vec![fx.return_stmt(call_leaf)], None, Span::default());

    let deep_inner = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.a_sym),
        fx.point_field(point_def, fx.b_sym),
        fx.int_ty,
    );
    let deep_expr = fx.bin(HirBinOp::Add, deep_inner, fx.point_field(point_def, fx.c_sym), fx.int_ty);
    let deep_body = HirBlock::simple(vec![fx.return_stmt(deep_expr)], None, Span::default());

    {
        let frozen = builder.context.frozen_mut();
        frozen.local_functions.insert(rec_id, &rec_fn);
        frozen.local_functions.insert(f_id, &f_fn);
        frozen.local_functions.insert(g_id, &g_fn);
        frozen.local_functions.insert(eff_err_id, &eff_err_fn);
        frozen.local_functions.insert(eff_mut_id, &eff_mut_fn);
        frozen.local_functions.insert(eff_assign_id, &eff_assign_fn);
        frozen.local_functions.insert(leaf_id, &leaf_fn);
    }

    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&call_rec_body), ..baseline_red },
            DependencyBudget::default(),
        ),
        Err(DependencyDecline::CyclicCall(rec_id))
    );
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&call_f_body), ..baseline_red },
            DependencyBudget::default(),
        ),
        Err(DependencyDecline::CyclicCall(f_id))
    );
    for (bad_body, expected_id) in [
        (&call_eff_err_body, eff_err_id),
        (&call_eff_mut_body, eff_mut_id),
        (&call_eff_assign_body, eff_assign_id),
    ] {
        assert_eq!(
            builder.analyze_space_extremum_dependencies(
                &candidate,
                ReductionExpr { body: Some(bad_body), ..baseline_red },
                DependencyBudget::default(),
            ),
            Err(DependencyDecline::EffectfulHelper(expected_id))
        );
    }
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&dyn_alias_body), ..baseline_red },
            DependencyBudget::default(),
        ),
        Err(DependencyDecline::DynamicAlias(mut_local))
    );

    // Budget caps: Nodes=2, ExprDepth=2, CallDepth=0.
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&deep_body), ..baseline_red },
            DependencyBudget { max_nodes: 2, max_expr_depth: 64, max_call_depth: 4 },
        ),
        Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::Nodes))
    );
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&deep_body), ..baseline_red },
            DependencyBudget { max_nodes: 2048, max_expr_depth: 2, max_call_depth: 4 },
        ),
        Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::ExprDepth))
    );
    assert_eq!(
        builder.analyze_space_extremum_dependencies(
            &candidate,
            ReductionExpr { body: Some(&call_leaf_body), ..baseline_red },
            DependencyBudget { max_nodes: 2048, max_expr_depth: 64, max_call_depth: 0 },
        ),
        Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::CallDepth))
    );
    assert!(builder.errors.is_empty());

    // Verify ordinary lowering via lower_reduction_expr is completely unaffected.
    let mut builder_analyzed = FunctionBuilder::new(&fx.types);
    let entry_a = builder_analyzed.fresh_block(Span::default());
    builder_analyzed.switch_to(entry_a);
    assert!(
        builder_analyzed
            .analyze_space_extremum_dependencies(
                &candidate,
                ReductionExpr { body: Some(&dyn_alias_body), ..baseline_red },
                DependencyBudget::default(),
            )
            .is_err()
    );
    assert!(builder_analyzed.errors.is_empty());

    let mut builder_plain = FunctionBuilder::new(&fx.types);
    let entry_b = builder_plain.fresh_block(Span::default());
    builder_plain.switch_to(entry_b);

    let lower_a = builder_analyzed.lower_reduction_expr(baseline_red);
    let lower_b = builder_plain.lower_reduction_expr(baseline_red);
    assert!(lower_a.is_some());
    assert_eq!(lower_a, lower_b);
    assert!(builder_analyzed.errors.is_empty());
    assert_eq!(builder_analyzed.errors, builder_plain.errors);
    assert_eq!(builder_analyzed.temps, builder_plain.temps);
    assert_eq!(builder_analyzed.storage.locals, builder_plain.storage.locals);
    let blocks_a: Vec<_> = builder_analyzed
        .blocks
        .iter()
        .map(|b| (b.id, &b.statements, &b.terminator, b.span))
        .collect();
    let blocks_b: Vec<_> = builder_plain
        .blocks
        .iter()
        .map(|b| (b.id, &b.statements, &b.terminator, b.span))
        .collect();
    assert_eq!(blocks_a, blocks_b);
}
