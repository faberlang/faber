use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::safety::{
    InputStability, ReuseLegality, SafetyInputFacts, SpaceSafetyReport,
};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirLiteral, HirLocal,
    HirLocalSize, HirParam, HirParamMode, HirRangeKind, HirRangeStepFact, HirReductionOp, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct DialsRowFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    inf_ty: TypeId,
    float_ty: TypeId,
    tensor_2x3_ty: TypeId,
    tensor_2x2_ty: TypeId,
    tensor_3x2_ty: TypeId,
    tensor_2_ty: TypeId,
    tensor_dyn_1d_ty: TypeId,
    tensor_float_2x3_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DialsRowFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let float_ty = types.primitive(Primitive::Float);
        let d2 = types.intern_index(IndexExpr::Literal(2));
        let d3 = types.intern_index(IndexExpr::Literal(3));
        let dyn_r = types.intern_index(IndexExpr::Param(Symbol(99)));
        let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
        let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
        let shape_3x2 = types.intern_index(IndexExpr::Tuple(vec![d3, d2]));
        let shape_2 = types.intern_index(IndexExpr::Tuple(vec![d2]));
        let shape_dyn_1d = types.intern_index(IndexExpr::Tuple(vec![dyn_r]));

        let tensor_2x3_ty = types.tensor_with_shape(inf_ty, shape_2x3);
        let tensor_2x2_ty = types.tensor_with_shape(inf_ty, shape_2x2);
        let tensor_3x2_ty = types.tensor_with_shape(inf_ty, shape_3x2);
        let tensor_2_ty = types.tensor_with_shape(inf_ty, shape_2);
        let tensor_dyn_1d_ty = types.tensor_with_shape(inf_ty, shape_dyn_1d);
        let tensor_float_2x3_ty = types.tensor_with_shape(float_ty, shape_2x3);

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
                    extent: d3,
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
                    extent: d3,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: c_id,
                    origin: None,
                    name: c_sym,
                    order: 2,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    extent: d2,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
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
            inf_ty,
            float_ty,
            tensor_2x3_ty,
            tensor_2x2_ty,
            tensor_3x2_ty,
            tensor_2_ty,
            tensor_dyn_1d_ty,
            tensor_float_2x3_ty,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(2000),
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

    fn point_field(&self, point_def: DefId, field_sym: Symbol) -> HirExpression {
        let point = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(self.int_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn add(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        let ty = lhs.ty.unwrap_or(self.int_ty);
        self.bin(HirBinOp::Add, lhs, rhs, ty)
    }

    fn sub(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        let ty = lhs.ty.unwrap_or(self.int_ty);
        self.bin(HirBinOp::Sub, lhs, rhs, ty)
    }

    fn mul(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        let ty = lhs.ty.unwrap_or(self.int_ty);
        self.bin(HirBinOp::Mul, lhs, rhs, ty)
    }

    fn tuple_expr(&self, elems: Vec<HirExpression>) -> HirExpression {
        self.expr(HirExpressionKind::Tuple(elems, None), Some(self.int_ty))
    }

    fn index_1d(&self, base: HirExpression, idx: HirExpression, elem_ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(idx)), Some(elem_ty))
    }

    fn index_2d(
        &self,
        base: HirExpression,
        idx0: HirExpression,
        idx1: HirExpression,
        elem_ty: TypeId,
    ) -> HirExpression {
        let tuple = self.tuple_expr(vec![idx0, idx1]);
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(tuple)), Some(elem_ty))
    }

    fn range_excl(&self, start: HirExpression, end: HirExpression, descending: bool) -> HirExpression {
        self.expr(
            HirExpressionKind::Range {
                start: Box::new(start),
                end: Box::new(end),
                step: None,
                implied_start: true,
                descending,
                kind: HirRangeKind::Exclusive,
                step_fact: HirRangeStepFact::Absent,
            },
            Some(self.int_ty),
        )
    }

    fn sum_reduction(&self, source: HirExpression, row_var: DefId, row_sym: Symbol, body: HirBlock) -> HirExpression {
        let ret_ty = body
            .statements
            .iter()
            .find_map(|s| match &s.kind {
                HirStatementKind::Return(Some(e)) => e.ty,
                _ => None,
            })
            .unwrap_or(self.int_ty);
        self.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((row_var, row_sym)),
                filter: None,
                body: Some(body),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(ret_ty),
        )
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

fn dials_tensor_inputs(
    tensor_a: DefId,
    tensor_b: DefId,
    tensor_c: DefId,
    tensor_t: DefId,
    t_vals: Vec<i128>,
) -> FxHashMap<DefId, EvalTensorInput> {
    let mut map = FxHashMap::default();
    map.insert(tensor_a, EvalTensorInput { shape: vec![2, 3], data: vec![0, 2, 1, 0, 4, 2] });
    map.insert(tensor_b, EvalTensorInput { shape: vec![2, 3], data: vec![0, 1, 3, 0, -1, -3] });
    map.insert(tensor_c, EvalTensorInput { shape: vec![2, 2], data: vec![0, 2, 0, 4] });
    map.insert(tensor_t, EvalTensorInput { shape: vec![2], data: t_vals });
    map
}

fn direct_dials_row_scores(
    a_data: &[i128],
    b_data: &[i128],
    c_data: &[i128],
    t_data: &[i128],
    w_data: Option<&[i128]>,
    row_len: usize,
) -> Vec<i128> {
    let mut out = Vec::with_capacity(18);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..2 {
                let mut total = 0i128;
                for r in 0..row_len {
                    let u = a_data[r * 3 + i] + b_data[r * 3 + j] + c_data[r * 2 + k] - t_data[r];
                    let w = w_data.map_or(1, |ws| ws[r]);
                    total += w * u * u;
                }
                out.push(total);
            }
        }
    }
    out
}

fn collect_all_18_table_scores(tables: &EvaluatedFactorTables) -> Vec<i128> {
    let extents = [3usize, 3, 2];
    let mut out = Vec::with_capacity(18);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..2 {
                out.push(tables.evaluate_at_positions(&[i, j, k], &extents).unwrap());
            }
        }
    }
    out
}

fn extract_with_safety<'a>(
    builder: &FunctionBuilder<'a>,
    reduction: ReductionExpr<'a>,
    facts: &SafetyInputFacts,
) -> Result<RowFactorPlan, RowFactorDecline> {
    let candidate = builder
        .discover_space_extremum_candidate(reduction)
        .unwrap();
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
        .unwrap();
    let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, facts);
    builder.extract_space_extremum_row_factors(&candidate, reduction, &safety, NormalizeBudget::default())
}

#[test]
fn space_opt_2_2_two_row_dials_control_matches_all_18_scores_and_zero_rows() {
    let fx = DialsRowFixture::new();
    let tensor_a = DefId(300);
    let tensor_b = DefId(301);
    let tensor_c = DefId(302);
    let tensor_t = DefId(303);

    let score_fn_id = DefId(400);
    let p_i = DefId(401);
    let p_j = DefId(402);
    let p_k = DefId(403);
    let row_var = DefId(404);
    let u_local = DefId(405);

    let build_score_body = |row_end: HirExpression| {
        let row_range = fx.range_excl(fx.int_lit(0), row_end, false);
        let a_ri = fx.index_2d(
            fx.path(tensor_a, fx.tensor_2x3_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(p_i, fx.int_ty),
            fx.inf_ty,
        );
        let b_rj = fx.index_2d(
            fx.path(tensor_b, fx.tensor_2x3_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(p_j, fx.int_ty),
            fx.inf_ty,
        );
        let c_rk = fx.index_2d(
            fx.path(tensor_c, fx.tensor_2x2_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(p_k, fx.int_ty),
            fx.inf_ty,
        );
        let t_r = fx.index_1d(fx.path(tensor_t, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);
        let u_expr = fx.sub(fx.add(fx.add(a_ri, b_rj), c_rk), t_r);
        let u_stmt = fx.local_stmt(u_local, Symbol(405), fx.inf_ty, u_expr);
        let u_sq = fx.mul(fx.path(u_local, fx.inf_ty), fx.path(u_local, fx.inf_ty));
        let sum_body = HirBlock::simple(vec![u_stmt, fx.return_stmt(u_sq)], None, Span::default());
        let sum_expr = fx.sum_reduction(row_range, row_var, Symbol(404), sum_body);
        HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default())
    };

    let score_fn = make_pure_function(
        Symbol(400),
        vec![
            (p_i, Symbol(401), fx.int_ty),
            (p_j, Symbol(402), fx.int_ty),
            (p_k, Symbol(403), fx.int_ty),
        ],
        fx.inf_ty,
        build_score_body(fx.int_lit(2)),
    );

    let point_def = DefId(100);
    let coord_i = DefId(101);
    let coord_j = DefId(102);
    let coord_k = DefId(103);
    let binding = (point_def, Symbol(100));
    let coords = [(coord_i, fx.a_sym), (coord_j, fx.b_sym), (coord_k, fx.c_sym)];
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);

    let call_score = fx.call(
        score_fn_id,
        vec![
            fx.path(coord_i, fx.int_ty),
            fx.path(coord_j, fx.int_ty),
            fx.path(coord_k, fx.int_ty),
        ],
        fx.inf_ty,
    );
    let outer_body = HirBlock::simple(vec![fx.return_stmt(call_score)], None, Span::default());

    let mut builder = FunctionBuilder::new(&fx.types);
    builder
        .context
        .frozen_mut()
        .local_functions
        .insert(score_fn_id, &score_fn);

    let red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&outer_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let plan = extract_with_safety(&builder, red, &SafetyInputFacts::default()).unwrap();
    assert_eq!(plan.row_var, row_var);
    assert_eq!(plan.row_extent, RowExtentSpec::Static(2));
    assert_eq!(plan.captured_tensors, vec![tensor_a, tensor_b, tensor_c, tensor_t]);
    assert_eq!(plan.present_unary_axes, vec![0, 1, 2]);
    assert_eq!(plan.present_pairs, vec![(0, 1), (0, 2), (1, 2)]);
    assert_eq!(plan.residuals.len(), 1);
    assert!(plan.residuals[0].weight.is_none());
    assert!(
        plan.provenance
            .iter()
            .any(|p| p.helper_callee == Some(score_fn_id))
    );

    let descriptor = SpaceLoweringDescriptor::from_space_def(fx.space_def_id, &fx.types)
        .unwrap()
        .unwrap();
    let tensors = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    let tables = plan.evaluate_tables(&descriptor, 2, &tensors).unwrap();
    assert_eq!(tables.constant, 17);
    assert_eq!(tables.unary[&0].len(), 3);
    assert_eq!(tables.unary[&1].len(), 3);
    assert_eq!(tables.unary[&2].len(), 2);
    assert_eq!(tables.pairs[&(0, 1)].len(), 9);
    assert_eq!(tables.pairs[&(0, 2)].len(), 6);
    assert_eq!(tables.pairs[&(1, 2)].len(), 6);

    let expected_3068 = vec![17, 13, 13, 5, 17, 1, 13, 49, 5, 37, 1, 25, 10, 26, 4, 16, 4, 8];
    let direct_scores = direct_dials_row_scores(
        &tensors[&tensor_a].data,
        &tensors[&tensor_b].data,
        &tensors[&tensor_c].data,
        &tensors[&tensor_t].data,
        None,
        2,
    );
    let actual_scores = collect_all_18_table_scores(&tables);
    assert_eq!(actual_scores, direct_scores);
    assert_eq!(actual_scores, expected_3068);

    // Zero-length row domain on both `row_len = 0` evaluation and explicit `0..0` HIR extraction.
    let zero_tables = plan.evaluate_tables(&descriptor, 0, &tensors).unwrap();
    assert_eq!(zero_tables.constant, 0);
    assert!(zero_tables.unary[&0].iter().all(|&v| v == 0));
    assert!(zero_tables.unary[&1].iter().all(|&v| v == 0));
    assert!(zero_tables.unary[&2].iter().all(|&v| v == 0));
    assert!(zero_tables.pairs[&(0, 1)].iter().all(|&v| v == 0));
    assert!(zero_tables.pairs[&(0, 2)].iter().all(|&v| v == 0));
    assert!(zero_tables.pairs[&(1, 2)].iter().all(|&v| v == 0));
    let zero_scores = collect_all_18_table_scores(&zero_tables);
    let direct_zero = direct_dials_row_scores(
        &tensors[&tensor_a].data,
        &tensors[&tensor_b].data,
        &tensors[&tensor_c].data,
        &tensors[&tensor_t].data,
        None,
        0,
    );
    assert_eq!(zero_scores, vec![0i128; 18]);
    assert_eq!(zero_scores, direct_zero);

    let zero_fn_id = DefId(450);
    let zero_fn = make_pure_function(
        Symbol(450),
        vec![
            (p_i, Symbol(401), fx.int_ty),
            (p_j, Symbol(402), fx.int_ty),
            (p_k, Symbol(403), fx.int_ty),
        ],
        fx.inf_ty,
        build_score_body(fx.int_lit(0)),
    );
    let mut zero_builder = FunctionBuilder::new(&fx.types);
    zero_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(zero_fn_id, &zero_fn);
    let call_zero = fx.call(
        zero_fn_id,
        vec![
            fx.path(coord_i, fx.int_ty),
            fx.path(coord_j, fx.int_ty),
            fx.path(coord_k, fx.int_ty),
        ],
        fx.inf_ty,
    );
    let zero_outer_body = HirBlock::simple(vec![fx.return_stmt(call_zero)], None, Span::default());
    let zero_red = ReductionExpr { body: Some(&zero_outer_body), ..red };
    let mut zero_facts = SafetyInputFacts::default();
    zero_facts.row_var_extents.insert(row_var, 2);
    let zero_plan = extract_with_safety(&zero_builder, zero_red, &zero_facts).unwrap();
    assert_eq!(zero_plan.row_extent, RowExtentSpec::Static(0));
    let zero_plan_tables = zero_plan.evaluate_tables(&descriptor, 0, &tensors).unwrap();
    assert_eq!(collect_all_18_table_scores(&zero_plan_tables), vec![0i128; 18]);

    assert!(builder.errors.is_empty());
    assert!(zero_builder.errors.is_empty());
}

#[test]
fn space_opt_2_2_dynamic_target_change_and_row_weights_without_reanalysis() {
    let fx = DialsRowFixture::new();
    let tensor_a = DefId(310);
    let tensor_b = DefId(311);
    let tensor_c = DefId(312);
    let tensor_t = DefId(313);
    let tensor_w = DefId(314);

    let point_def = DefId(110);
    let coord_i = DefId(111);
    let coord_j = DefId(112);
    let coord_k = DefId(113);
    let binding = (point_def, Symbol(110));
    let coords = [(coord_i, fx.a_sym), (coord_j, fx.b_sym), (coord_k, fx.c_sym)];
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);

    let row_var = DefId(500);
    let u_local = DefId(501);
    let row_range = fx.range_excl(fx.int_lit(0), fx.int_lit(2), false);
    let a_ri = fx.index_2d(
        fx.path(tensor_a, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_i, fx.int_ty),
        fx.inf_ty,
    );
    let b_rj = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_j, fx.int_ty),
        fx.inf_ty,
    );
    let c_rk = fx.index_2d(
        fx.path(tensor_c, fx.tensor_2x2_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_k, fx.int_ty),
        fx.inf_ty,
    );
    let t_r = fx.index_1d(fx.path(tensor_t, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);
    let u_expr = fx.sub(fx.add(fx.add(a_ri, b_rj), c_rk), t_r);
    let u_stmt = fx.local_stmt(u_local, Symbol(501), fx.inf_ty, u_expr);
    let u_sq = fx.mul(fx.path(u_local, fx.inf_ty), fx.path(u_local, fx.inf_ty));

    let unweighted_sum = fx.sum_reduction(
        row_range.clone(),
        row_var,
        Symbol(500),
        HirBlock::simple(vec![u_stmt.clone(), fx.return_stmt(u_sq.clone())], None, Span::default()),
    );
    let unweighted_body = HirBlock::simple(vec![fx.return_stmt(unweighted_sum)], None, Span::default());

    let builder = FunctionBuilder::new(&fx.types);
    let red_unweighted = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&unweighted_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let plan = extract_with_safety(&builder, red_unweighted, &SafetyInputFacts::default()).unwrap();
    let descriptor = SpaceLoweringDescriptor::from_space_def(fx.space_def_id, &fx.types)
        .unwrap()
        .unwrap();

    // 1. Evaluate with T = [0, 0] on the exact same plan (no reanalysis).
    let tensors_zero_t = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![0, 0]);
    let tables_zero_t = plan
        .evaluate_tables(&descriptor, 2, &tensors_zero_t)
        .unwrap();
    let scores_zero_t = collect_all_18_table_scores(&tables_zero_t);
    let direct_zero_t = direct_dials_row_scores(
        &tensors_zero_t[&tensor_a].data,
        &tensors_zero_t[&tensor_b].data,
        &tensors_zero_t[&tensor_c].data,
        &tensors_zero_t[&tensor_t].data,
        None,
        2,
    );
    assert_eq!(scores_zero_t, direct_zero_t);
    assert_eq!(scores_zero_t[0], 0);
    assert_eq!(scores_zero_t.iter().filter(|&&s| s == 0).count(), 1);
    let min_val = *scores_zero_t.iter().min().unwrap();
    assert_eq!(min_val, 0);

    // 2. Re-evaluate with T = [4, 1] on the exact same plan -> matches #3068 identically (zero leakage).
    let tensors_orig_t = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    let tables_orig_t = plan
        .evaluate_tables(&descriptor, 2, &tensors_orig_t)
        .unwrap();
    assert_eq!(
        collect_all_18_table_scores(&tables_orig_t),
        vec![17, 13, 13, 5, 17, 1, 13, 49, 5, 37, 1, 25, 10, 26, 4, 16, 4, 8]
    );

    // 3. Weighted two-row control W[r] * (u * u).
    let w_r = fx.index_1d(fx.path(tensor_w, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);
    let weighted_term = fx.mul(w_r, u_sq);
    let weighted_sum = fx.sum_reduction(
        row_range,
        row_var,
        Symbol(500),
        HirBlock::simple(vec![u_stmt, fx.return_stmt(weighted_term)], None, Span::default()),
    );
    let weighted_body = HirBlock::simple(vec![fx.return_stmt(weighted_sum)], None, Span::default());
    let red_weighted = ReductionExpr { body: Some(&weighted_body), ..red_unweighted };
    let weighted_plan = extract_with_safety(&builder, red_weighted, &SafetyInputFacts::default()).unwrap();
    assert_eq!(
        weighted_plan.captured_tensors,
        vec![tensor_a, tensor_b, tensor_c, tensor_t, tensor_w]
    );
    assert!(matches!(
        weighted_plan.residuals[0].weight,
        Some(RowWeightTerm::RowRead(ref r)) if r.tensor_def_id == tensor_w && r.axis_slot.is_none()
    ));

    // W = [1, 0] -> first residual squared only: (a + b + c - 4)^2
    let mut tensors_w10 = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    tensors_w10.insert(tensor_w, EvalTensorInput { shape: vec![2], data: vec![1, 0] });
    let tables_w10 = weighted_plan
        .evaluate_tables(&descriptor, 2, &tensors_w10)
        .unwrap();
    let expected_w10 = direct_dials_row_scores(
        &tensors_w10[&tensor_a].data,
        &tensors_w10[&tensor_b].data,
        &tensors_w10[&tensor_c].data,
        &tensors_w10[&tensor_t].data,
        Some(&[1, 0]),
        2,
    );
    assert_eq!(collect_all_18_table_scores(&tables_w10), expected_w10);

    // W = [2, 3] on the same weighted plan -> 2 * u^2 + 3 * v^2
    let mut tensors_w23 = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    tensors_w23.insert(tensor_w, EvalTensorInput { shape: vec![2], data: vec![2, 3] });
    let tables_w23 = weighted_plan
        .evaluate_tables(&descriptor, 2, &tensors_w23)
        .unwrap();
    let expected_w23 = direct_dials_row_scores(
        &tensors_w23[&tensor_a].data,
        &tensors_w23[&tensor_b].data,
        &tensors_w23[&tensor_c].data,
        &tensors_w23[&tensor_t].data,
        Some(&[2, 3]),
        2,
    );
    assert_eq!(collect_all_18_table_scores(&tables_w23), expected_w23);

    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_2_2_swapped_tensors_multi_axis_read_and_axis_dependent_weight() {
    let fx = DialsRowFixture::new();
    let tensor_a = DefId(320);
    let tensor_b = DefId(321);
    let tensor_c = DefId(322);
    let tensor_t = DefId(323);

    let point_def = DefId(120);
    let coord_i = DefId(121);
    let coord_j = DefId(122);
    let coord_k = DefId(123);
    let binding = (point_def, Symbol(120));
    let coords = [(coord_i, fx.a_sym), (coord_j, fx.b_sym), (coord_k, fx.c_sym)];
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);

    let row_var = DefId(600);
    let row_range = fx.range_excl(fx.int_lit(0), fx.int_lit(2), false);

    // 1. Swapped tensor slots: B[r, i] + A[r, j] + C[r, k] - T[r]
    let b_ri = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_i, fx.int_ty),
        fx.inf_ty,
    );
    let a_rj = fx.index_2d(
        fx.path(tensor_a, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_j, fx.int_ty),
        fx.inf_ty,
    );
    let c_rk = fx.index_2d(
        fx.path(tensor_c, fx.tensor_2x2_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_k, fx.int_ty),
        fx.inf_ty,
    );
    let t_r = fx.index_1d(fx.path(tensor_t, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);
    let swapped_u = fx.sub(fx.add(fx.add(b_ri, a_rj), c_rk), t_r.clone());
    let u_local = DefId(601);
    let u_stmt = fx.local_stmt(u_local, Symbol(601), fx.inf_ty, swapped_u);
    let u_sq = fx.mul(fx.path(u_local, fx.inf_ty), fx.path(u_local, fx.inf_ty));
    let swapped_sum = fx.sum_reduction(
        row_range.clone(),
        row_var,
        Symbol(600),
        HirBlock::simple(vec![u_stmt.clone(), fx.return_stmt(u_sq.clone())], None, Span::default()),
    );
    let swapped_body = HirBlock::simple(vec![fx.return_stmt(swapped_sum)], None, Span::default());

    let builder = FunctionBuilder::new(&fx.types);
    let base_red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&swapped_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let swapped_plan = extract_with_safety(&builder, base_red, &SafetyInputFacts::default()).unwrap();
    let res = &swapped_plan.residuals[0];
    assert!(matches!(
        &res.axis_atoms[&0][0].source,
        RowAtomSource::AxisRead(r) if r.tensor_def_id == tensor_b && r.axis_slot.is_some_and(|s| s.axis_index == 0)
    ));
    assert!(matches!(
        &res.axis_atoms[&1][0].source,
        RowAtomSource::AxisRead(r) if r.tensor_def_id == tensor_a && r.axis_slot.is_some_and(|s| s.axis_index == 1)
    ));
    assert!(matches!(
        &res.axis_atoms[&2][0].source,
        RowAtomSource::AxisRead(r) if r.tensor_def_id == tensor_c && r.axis_slot.is_some_and(|s| s.axis_index == 2)
    ));

    let descriptor = SpaceLoweringDescriptor::from_space_def(fx.space_def_id, &fx.types)
        .unwrap()
        .unwrap();
    let tensors = dials_tensor_inputs(tensor_a, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    let swapped_tables = swapped_plan
        .evaluate_tables(&descriptor, 2, &tensors)
        .unwrap();
    // Swapped direct loop passes B for axis 0 (i) and A for axis 1 (j).
    let expected_swapped = direct_dials_row_scores(
        &tensors[&tensor_b].data,
        &tensors[&tensor_a].data,
        &tensors[&tensor_c].data,
        &tensors[&tensor_t].data,
        None,
        2,
    );
    assert_eq!(collect_all_18_table_scores(&swapped_tables), expected_swapped);

    // 2a. Multi-axis read: A[r, i + j] -> MultiAxisReadNotAdmitted
    let i_plus_j = fx.add(fx.path(coord_i, fx.int_ty), fx.path(coord_j, fx.int_ty));
    let multi_rij = fx.index_2d(
        fx.path(tensor_a, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        i_plus_j,
        fx.int_ty,
    );
    let multi_rij_id = multi_rij.id;
    let multi_rij_sq = fx.mul(multi_rij.clone(), multi_rij);
    let multi_rij_sum = fx.sum_reduction(
        row_range.clone(),
        row_var,
        Symbol(600),
        HirBlock::simple(vec![fx.return_stmt(multi_rij_sq)], None, Span::default()),
    );
    let multi_rij_body = HirBlock::simple(vec![fx.return_stmt(multi_rij_sum)], None, Span::default());
    let multi_rij_red = ReductionExpr { body: Some(&multi_rij_body), ..base_red };
    let cand_multi_1 = builder
        .discover_space_extremum_candidate(multi_rij_red)
        .unwrap();
    let safety_admitted = SpaceSafetyReport {
        legality: ReuseLegality::SpeculatableUnconditionally,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty: false,
        admitted_member_count: Some(18),
    };
    assert_eq!(
        builder.extract_space_extremum_row_factors(
            &cand_multi_1,
            multi_rij_red,
            &safety_admitted,
            NormalizeBudget::default(),
        ),
        Err(RowFactorDecline::MultiAxisReadNotAdmitted { expr_id: multi_rij_id, axes: vec![0, 1] })
    );

    // 2b. Multi-axis read without row var: A[i, j] -> MultiAxisReadNotAdmitted
    let multi_ij = fx.index_2d(
        fx.path(tensor_a, fx.tensor_2x3_ty),
        fx.path(coord_i, fx.int_ty),
        fx.path(coord_j, fx.int_ty),
        fx.int_ty,
    );
    let multi_ij_id = multi_ij.id;
    let multi_ij_sq = fx.mul(multi_ij.clone(), multi_ij);
    let multi_ij_sum = fx.sum_reduction(
        row_range.clone(),
        row_var,
        Symbol(600),
        HirBlock::simple(vec![fx.return_stmt(multi_ij_sq)], None, Span::default()),
    );
    let multi_ij_body = HirBlock::simple(vec![fx.return_stmt(multi_ij_sum)], None, Span::default());
    let multi_ij_red = ReductionExpr { body: Some(&multi_ij_body), ..base_red };
    let cand_multi_2 = builder
        .discover_space_extremum_candidate(multi_ij_red)
        .unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(
            &cand_multi_2,
            multi_ij_red,
            &safety_admitted,
            NormalizeBudget::default(),
        ),
        Err(RowFactorDecline::MultiAxisReadNotAdmitted { expr_id: multi_ij_id, axes: vec![0, 1] })
    );

    // 3. Axis-dependent row weight: A[r, i] * (u * u) -> NonAxisInvariantWeight
    let a_ri = fx.index_2d(
        fx.path(tensor_a, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_i, fx.int_ty),
        fx.inf_ty,
    );
    let a_ri_id = a_ri.id;
    let axis_weighted = fx.mul(a_ri, u_sq);
    let axis_w_sum = fx.sum_reduction(
        row_range,
        row_var,
        Symbol(600),
        HirBlock::simple(vec![u_stmt, fx.return_stmt(axis_weighted)], None, Span::default()),
    );
    let axis_w_body = HirBlock::simple(vec![fx.return_stmt(axis_w_sum)], None, Span::default());
    let axis_w_red = ReductionExpr { body: Some(&axis_w_body), ..base_red };
    let axis_w_res = extract_with_safety(&builder, axis_w_red, &SafetyInputFacts::default());
    assert_eq!(axis_w_res, Err(RowFactorDecline::NonAxisInvariantWeight(a_ri_id)));

    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_2_2_dynamic_extent_transposed_multi_residual_and_clean_declines() {
    let fx = DialsRowFixture::new();
    let tensor_a_t = DefId(330); // shape [3, 2], indexed A_T[i, r]
    let tensor_b = DefId(331);
    let tensor_c = DefId(332);
    let tensor_t = DefId(333);
    let row_len_def = DefId(334);

    let point_def = DefId(130);
    let coord_i = DefId(131);
    let coord_j = DefId(132);
    let coord_k = DefId(133);
    let binding = (point_def, Symbol(130));
    let coords = [(coord_i, fx.a_sym), (coord_j, fx.b_sym), (coord_k, fx.c_sym)];
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.inf_ty);

    let row_var = DefId(700);
    let dyn_end = fx.path(row_len_def, fx.int_ty);
    let dyn_end_id = dyn_end.id;
    let dyn_range = fx.range_excl(fx.int_lit(0), dyn_end, false);

    // Transposed read A_T[i, r] + AxisValue read B[r, p.a] + C[r, k] - T[r], plus second residual (C[r, k] - 1)^2
    let a_ir = fx.index_2d(
        fx.path(tensor_a_t, fx.tensor_3x2_ty),
        fx.path(coord_i, fx.int_ty),
        fx.path(row_var, fx.int_ty),
        fx.inf_ty,
    );
    let b_rj = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_j, fx.int_ty),
        fx.inf_ty,
    );
    let c_rk = fx.index_2d(
        fx.path(tensor_c, fx.tensor_2x2_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_k, fx.int_ty),
        fx.inf_ty,
    );
    let t_r = fx.index_1d(fx.path(tensor_t, fx.tensor_dyn_1d_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);

    let u = fx.sub(fx.add(fx.add(a_ir, b_rj), c_rk.clone()), t_r);
    let v = fx.sub(c_rk, fx.int_lit(1));
    let u_id = DefId(701);
    let v_id = DefId(702);
    let u_stmt = fx.local_stmt(u_id, Symbol(701), fx.inf_ty, u);
    let v_stmt = fx.local_stmt(v_id, Symbol(702), fx.inf_ty, v);
    let u_sq = fx.mul(fx.path(u_id, fx.inf_ty), fx.path(u_id, fx.inf_ty));
    let v_sq = fx.mul(fx.path(v_id, fx.inf_ty), fx.path(v_id, fx.inf_ty));
    let sum_uv = fx.sum_reduction(
        dyn_range,
        row_var,
        Symbol(700),
        HirBlock::simple(vec![u_stmt, v_stmt, fx.return_stmt(fx.add(u_sq, v_sq))], None, Span::default()),
    );
    let outer_uv = HirBlock::simple(vec![fx.return_stmt(sum_uv)], None, Span::default());

    let builder = FunctionBuilder::new(&fx.types);
    let base_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&outer_uv),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let mut facts = SafetyInputFacts::default();
    facts
        .input_stability
        .insert(row_len_def, InputStability::ProvenReadOnlyScalar);
    facts
        .input_stability
        .insert(tensor_t, InputStability::ProvenReadOnlyContainer { extents: vec![2] });
    facts.row_var_extents.insert(row_var, 2);

    let dyn_plan = extract_with_safety(&builder, base_red, &facts).unwrap();
    assert_eq!(dyn_plan.row_extent, RowExtentSpec::Dynamic { source_expr_id: dyn_end_id });
    assert_eq!(dyn_plan.residuals.len(), 2);
    assert!(matches!(
        &dyn_plan.residuals[0].axis_atoms[&0][0].source,
        RowAtomSource::AxisRead(r) if r.row_dim == 1 && r.axis_slot.is_some_and(|s| s.dim == 0 && s.axis_index == 0)
    ));
    assert_eq!(dyn_plan.present_pairs, vec![(0, 1), (0, 2), (1, 2)]);

    let descriptor = SpaceLoweringDescriptor::from_space_def(fx.space_def_id, &fx.types)
        .unwrap()
        .unwrap();
    let mut tensors = dials_tensor_inputs(tensor_a_t, tensor_b, tensor_c, tensor_t, vec![4, 1]);
    // Transpose A from [2, 3] to [3, 2]: A_T[i, r] = A[r, i].
    tensors.insert(tensor_a_t, EvalTensorInput { shape: vec![3, 2], data: vec![0, 0, 2, 4, 1, 2] });
    let tables = dyn_plan.evaluate_tables(&descriptor, 2, &tensors).unwrap();
    let actual = collect_all_18_table_scores(&tables);
    let base_scores = direct_dials_row_scores(
        &[0, 2, 1, 0, 4, 2],
        &tensors[&tensor_b].data,
        &tensors[&tensor_c].data,
        &tensors[&tensor_t].data,
        None,
        2,
    );
    let mut expected = Vec::with_capacity(18);
    let mut idx = 0;
    for _i in 0..3 {
        for _j in 0..3 {
            for k in 0..2 {
                let c0 = tensors[&tensor_c].data[k] - 1;
                let c1 = tensors[&tensor_c].data[2 + k] - 1;
                expected.push(base_scores[idx] + c0 * c0 + c1 * c1);
                idx += 1;
            }
        }
    }
    assert_eq!(actual, expected);

    // Clean decline checks (with builder.errors staying empty):
    let safety_ok = SpaceSafetyReport {
        legality: ReuseLegality::SpeculatableUnconditionally,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty: false,
        admitted_member_count: Some(18),
    };

    // a) MissingRowIndex: T[0] and A[r + 1, i]
    let static_range = fx.range_excl(fx.int_lit(0), fx.int_lit(2), false);
    let t_zero = fx.index_1d(fx.path(tensor_t, fx.tensor_2_ty), fx.int_lit(0), fx.int_ty);
    let t_zero_id = t_zero.id;
    let sum_missing_r = fx.sum_reduction(
        static_range.clone(),
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(fx.mul(t_zero.clone(), t_zero))], None, Span::default()),
    );
    let body_missing_r = HirBlock::simple(vec![fx.return_stmt(sum_missing_r)], None, Span::default());
    let red_missing_r = ReductionExpr { body: Some(&body_missing_r), ..base_red };
    let cand_missing_r = builder
        .discover_space_extremum_candidate(red_missing_r)
        .unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(
            &cand_missing_r,
            red_missing_r,
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(RowFactorDecline::MissingRowIndex(t_zero_id))
    );

    let r_plus_1 = fx.add(fx.path(row_var, fx.int_ty), fx.int_lit(1));
    let a_r1 = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        r_plus_1,
        fx.path(coord_i, fx.int_ty),
        fx.int_ty,
    );
    let a_r1_id = a_r1.id;
    let sum_arith_r = fx.sum_reduction(
        static_range.clone(),
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(fx.mul(a_r1.clone(), a_r1))], None, Span::default()),
    );
    let body_arith_r = HirBlock::simple(vec![fx.return_stmt(sum_arith_r)], None, Span::default());
    let red_arith_r = ReductionExpr { body: Some(&body_arith_r), ..base_red };
    let cand_arith_r = builder
        .discover_space_extremum_candidate(red_arith_r)
        .unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(&cand_arith_r, red_arith_r, &safety_ok, NormalizeBudget::default()),
        Err(RowFactorDecline::MissingRowIndex(a_r1_id))
    );

    // b) UnsupportedReductionForm: descending range and non-Sum inner reduction
    let desc_range = fx.range_excl(fx.int_lit(2), fx.int_lit(0), true);
    let desc_range_id = desc_range.id;
    let sum_desc = fx.sum_reduction(
        desc_range,
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(fx.int_lit(0))], None, Span::default()),
    );
    let body_desc = HirBlock::simple(vec![fx.return_stmt(sum_desc)], None, Span::default());
    let red_desc = ReductionExpr { body: Some(&body_desc), ..base_red };
    let cand_desc = builder.discover_space_extremum_candidate(red_desc).unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(&cand_desc, red_desc, &safety_ok, NormalizeBudget::default()),
        Err(RowFactorDecline::UnsupportedReductionForm(desc_range_id))
    );

    // c) UnsafeConversionOrType: float tensor read
    let f_read = fx.index_2d(
        fx.path(DefId(339), fx.tensor_float_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_i, fx.int_ty),
        fx.float_ty,
    );
    let sum_float = fx.sum_reduction(
        static_range.clone(),
        row_var,
        Symbol(700),
        HirBlock::simple(
            vec![fx.return_stmt(fx.bin(HirBinOp::Mul, f_read.clone(), f_read, fx.float_ty))],
            None,
            Span::default(),
        ),
    );
    let body_float = HirBlock::simple(vec![fx.return_stmt(sum_float)], None, Span::default());
    let red_float = ReductionExpr { body: Some(&body_float), ..base_red };
    let cand_float = builder
        .discover_space_extremum_candidate(red_float)
        .unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(&cand_float, red_float, &safety_ok, NormalizeBudget::default()),
        Err(RowFactorDecline::UnsafeConversionOrType(shell.id))
    );

    // c2) Dynamic row extent containing an axis-dependent call 0..helper(p.a) -> declines cleanly
    let ext_helper_id = DefId(750);
    let ext_param_id = DefId(751);
    let ext_helper = make_pure_function(
        Symbol(750),
        vec![(ext_param_id, Symbol(751), fx.int_ty)],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fx.path(ext_param_id, fx.int_ty))], None, Span::default()),
    );
    let mut ext_builder = FunctionBuilder::new(&fx.types);
    ext_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(ext_helper_id, &ext_helper);
    let dyn_call_end = fx.call(ext_helper_id, vec![fx.point_field(point_def, fx.a_sym)], fx.int_ty);
    let dyn_call_end_id = dyn_call_end.id;
    let dyn_call_range = fx.range_excl(fx.int_lit(0), dyn_call_end, false);
    let dyn_call_sum = fx.sum_reduction(
        dyn_call_range,
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(fx.int_lit(0))], None, Span::default()),
    );
    let dyn_call_body = HirBlock::simple(vec![fx.return_stmt(dyn_call_sum)], None, Span::default());
    let dyn_call_red = ReductionExpr { body: Some(&dyn_call_body), ..base_red };
    let cand_dyn_call = ext_builder
        .discover_space_extremum_candidate(dyn_call_red)
        .unwrap();
    assert_eq!(
        ext_builder.extract_space_extremum_row_factors(
            &cand_dyn_call,
            dyn_call_red,
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(RowFactorDecline::UnsupportedOperation(dyn_call_end_id))
    );
    assert!(ext_builder.errors.is_empty());

    // c3) Non-Sum inner reduction (Min) -> UnsupportedReductionForm
    let min_inner = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Min,
            source: Box::new(static_range.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(700))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(fx.int_lit(0))], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let min_inner_id = min_inner.id;
    let min_inner_body = HirBlock::simple(vec![fx.return_stmt(min_inner)], None, Span::default());
    let min_inner_red = ReductionExpr { body: Some(&min_inner_body), ..base_red };
    let cand_min_inner = builder
        .discover_space_extremum_candidate(min_inner_red)
        .unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(
            &cand_min_inner,
            min_inner_red,
            &safety_ok,
            NormalizeBudget::default(),
        ),
        Err(RowFactorDecline::UnsupportedReductionForm(min_inner_id))
    );

    // c4) DegreeExceeded: (u * u) * (u * u)
    let deg_b = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(coord_j, fx.int_ty),
        fx.inf_ty,
    );
    let deg_sq = fx.mul(deg_b.clone(), deg_b);
    let deg4 = fx.mul(deg_sq.clone(), deg_sq);
    let deg4_id = deg4.id;
    let deg4_sum = fx.sum_reduction(
        static_range,
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(deg4)], None, Span::default()),
    );
    let deg4_body = HirBlock::simple(vec![fx.return_stmt(deg4_sum)], None, Span::default());
    let deg4_red = ReductionExpr { body: Some(&deg4_body), ..base_red };
    let cand_deg4 = builder.discover_space_extremum_candidate(deg4_red).unwrap();
    assert_eq!(
        builder.extract_space_extremum_row_factors(&cand_deg4, deg4_red, &safety_ok, NormalizeBudget::default()),
        Err(RowFactorDecline::DegreeExceeded(deg4_id))
    );

    // d) Missing tensor error in evaluator
    let mut missing_tensors = tensors.clone();
    missing_tensors.remove(&tensor_b);
    assert_eq!(
        dyn_plan.evaluate_tables(&descriptor, 2, &missing_tensors),
        Err(RowEvalError::MissingTensor(tensor_b))
    );

    // e) AxisValue read: A[r, p.a] (mode == AxisValue)
    let a_pa = fx.index_2d(
        fx.path(tensor_b, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.point_field(point_def, fx.a_sym),
        fx.inf_ty,
    );
    let sum_pa = fx.sum_reduction(
        fx.range_excl(fx.int_lit(0), fx.int_lit(2), false),
        row_var,
        Symbol(700),
        HirBlock::simple(vec![fx.return_stmt(fx.mul(a_pa.clone(), a_pa))], None, Span::default()),
    );
    let body_pa = HirBlock::simple(vec![fx.return_stmt(sum_pa)], None, Span::default());
    let red_pa = ReductionExpr { body: Some(&body_pa), ..base_red };
    let plan_pa = extract_with_safety(&builder, red_pa, &SafetyInputFacts::default()).unwrap();
    assert!(matches!(
        &plan_pa.residuals[0].axis_atoms[&0][0].source,
        RowAtomSource::AxisRead(r) if r.axis_slot.is_some_and(|s| s.mode == RowAxisIndexMode::AxisValue && s.axis_index == 0)
    ));
    let pa_tables = plan_pa.evaluate_tables(&descriptor, 2, &tensors).unwrap();
    // For tensor_b: row 0 = [0, 1, 3], row 1 = [0, -1, -3]; axis `a` values = [0, 2, 1]:
    // pos 0 (a=0): B[0,0]^2 + B[1,0]^2 = 0 + 0 = 0
    // pos 1 (a=2): B[0,2]^2 + B[1,2]^2 = 9 + 9 = 18
    // pos 2 (a=1): B[0,1]^2 + B[1,1]^2 = 1 + 1 = 2
    assert_eq!(pa_tables.unary[&0], vec![0, 18, 2]);

    assert!(builder.errors.is_empty());
}
