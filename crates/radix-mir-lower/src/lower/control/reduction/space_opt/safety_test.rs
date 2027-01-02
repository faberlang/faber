use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirLiteral, HirLocal, HirLocalSize, HirParam, HirParamMode, HirRangeKind, HirRangeStepFact,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{
    AccessMarker, DensePosition, IndexExpr, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec,
    SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateExpr, SpaceRef, Type, TypeId, TypeTable,
    USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct SafetyFixture {
    types: TypeTable,
    int_ty: TypeId,
    u8_ty: TypeId,
    bool_ty: TypeId,
    float_ty: TypeId,
    tensor_2x3_ty: TypeId,
    mut_tensor_2x3_ty: TypeId,
    list_int_ty: TypeId,
    next_hir_id: Cell<u32>,
}

impl SafetyFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
        let bool_ty = types.primitive(Primitive::Bool);
        let float_ty = types.primitive(Primitive::Float);
        let d2 = types.intern_index(IndexExpr::Literal(2));
        let d3 = types.intern_index(IndexExpr::Literal(3));
        let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
        let tensor_2x3_ty = types.tensor_with_shape(int_ty, shape_2x3);
        let mut_tensor_2x3_ty = types.access_marker(AccessMarker::Mut, tensor_2x3_ty);
        let list_int_ty = types.intern(Type::Array(int_ty));
        Self {
            types,
            int_ty,
            u8_ty,
            bool_ty,
            float_ty,
            tensor_2x3_ty,
            mut_tensor_2x3_ty,
            list_int_ty,
            next_hir_id: Cell::new(5000),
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
        let point = self.expr(HirExpressionKind::Path(point_def), None);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(self.int_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn tuple_expr(&self, elems: Vec<HirExpression>) -> HirExpression {
        self.expr(HirExpressionKind::Tuple(elems, None), Some(self.int_ty))
    }

    fn index_expr(&self, base: HirExpression, idx: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(idx)), Some(ty))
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

fn register_int_space(
    types: &mut TypeTable,
    space_def_id: DefId,
    axes: Vec<(DefId, Symbol, SpaceAxisDomain, u64)>,
    predicate: SpacePredicateExpr,
) -> (TypeId, TypeId) {
    let int_ty = types.primitive(Primitive::Int);
    let axis_specs = axes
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
    let spec = SpaceDomainSpec {
        space_def_id,
        type_param_names: Vec::new(),
        axes: axis_specs,
        methods: Vec::new(),
        predicate,
    };
    types.register_space_domain(space_def_id, spec);
    (types.space(space_def_id), types.point(SpaceRef::Named(space_def_id)))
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
fn space_opt_1_4_pure_immutable_array_proven_vs_unknown_index() {
    let mut fx = SafetyFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 1);
    let a_def = DefId(USER_DEF_ID_BASE + 2);
    let a_sym = Symbol(10);
    let (space_ty, _point_ty) = register_int_space(
        &mut fx.types,
        space_def,
        vec![(
            a_def,
            a_sym,
            SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
            3,
        )],
        SpacePredicateExpr::bool(true),
    );

    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);

    let tensor_x = DefId(200);
    let row_var = DefId(201);
    let row_range = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(0)),
            end: Box::new(fx.int_lit(2)),
            step: None,
            implied_start: true,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        Some(fx.int_ty),
    );

    // 1. Proven read: sum_{r in 0..2} X[r, p.a] with X: tensor<i64, [2, 3]>
    let read_proven = fx.index_expr(
        fx.path(tensor_x, fx.tensor_2x3_ty),
        fx.tuple_expr(vec![fx.path(row_var, fx.int_ty), fx.point_field(point_def, a_sym)]),
        fx.int_ty,
    );
    let sum_proven = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(row_range.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(201))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(read_proven)], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let body_proven = HirBlock::simple(vec![fx.return_stmt(sum_proven)], None, Span::default());

    let builder = FunctionBuilder::new(&fx.types);
    let red_proven = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_proven),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let cand = builder
        .discover_space_extremum_candidate(red_proven)
        .unwrap();
    let deps_proven = builder
        .analyze_space_extremum_dependencies(&cand, red_proven, DependencyBudget::default())
        .unwrap();
    let report_proven =
        builder.analyze_space_extremum_safety(&cand, red_proven, &deps_proven, &SafetyInputFacts::default());
    assert_eq!(report_proven.legality, ReuseLegality::SpeculatableUnconditionally);
    assert!(report_proven.can_speculate_unconditionally());
    assert!(report_proven.can_reuse_under_mask());
    assert_eq!(
        report_proven.captured_inputs.get(&tensor_x),
        Some(&InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] })
    );

    // 2. Unknown captured index variable k -> Declined(UnprovenIndexBounds)
    let k_def = DefId(210);
    let idx_unknown = fx.index_expr(
        fx.path(tensor_x, fx.tensor_2x3_ty),
        fx.tuple_expr(vec![fx.path(row_var, fx.int_ty), fx.path(k_def, fx.int_ty)]),
        fx.int_ty,
    );
    let idx_unknown_id = idx_unknown.id;
    let sum_unknown = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(row_range.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(201))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(idx_unknown)], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let body_unknown = HirBlock::simple(vec![fx.return_stmt(sum_unknown)], None, Span::default());
    let red_unknown = ReductionExpr { body: Some(&body_unknown), ..red_proven };
    let deps_unknown = builder
        .analyze_space_extremum_dependencies(&cand, red_unknown, DependencyBudget::default())
        .unwrap();
    let report_unknown =
        builder.analyze_space_extremum_safety(&cand, red_unknown, &deps_unknown, &SafetyInputFacts::default());
    assert_eq!(
        report_unknown.legality,
        ReuseLegality::Declined {
            failing_expr: Some(idx_unknown_id),
            reason: SafetyDeclineReason::UnprovenIndexBounds,
        }
    );
    assert!(!report_unknown.can_speculate_unconditionally());
    assert!(!report_unknown.can_reuse_under_mask());

    // 3. Out-of-bounds index (p.a + 5) -> Declined(UnprovenIndexBounds)
    let oob_idx = fx.bin(HirBinOp::Add, fx.point_field(point_def, a_sym), fx.int_lit(5), fx.int_ty);
    let idx_oob = fx.index_expr(
        fx.path(tensor_x, fx.tensor_2x3_ty),
        fx.tuple_expr(vec![fx.int_lit(0), oob_idx]),
        fx.int_ty,
    );
    let idx_oob_id = idx_oob.id;
    let body_oob = HirBlock::simple(vec![fx.return_stmt(idx_oob)], None, Span::default());
    let red_oob = ReductionExpr { body: Some(&body_oob), ..red_proven };
    let deps_oob = builder
        .analyze_space_extremum_dependencies(&cand, red_oob, DependencyBudget::default())
        .unwrap();
    let report_oob = builder.analyze_space_extremum_safety(&cand, red_oob, &deps_oob, &SafetyInputFacts::default());
    assert_eq!(
        report_oob.legality,
        ReuseLegality::Declined { failing_expr: Some(idx_oob_id), reason: SafetyDeclineReason::UnprovenIndexBounds }
    );

    // 4. Unbounded list container -> Declined(UnprovenIndexBounds)
    let list_def = DefId(220);
    let list_read = fx.index_expr(fx.path(list_def, fx.list_int_ty), fx.point_field(point_def, a_sym), fx.int_ty);
    let list_read_id = list_read.id;
    let body_list = HirBlock::simple(vec![fx.return_stmt(list_read)], None, Span::default());
    let red_list = ReductionExpr { body: Some(&body_list), ..red_proven };
    let deps_list = builder
        .analyze_space_extremum_dependencies(&cand, red_list, DependencyBudget::default())
        .unwrap();
    let report_list = builder.analyze_space_extremum_safety(&cand, red_list, &deps_list, &SafetyInputFacts::default());
    assert_eq!(
        report_list.legality,
        ReuseLegality::Declined { failing_expr: Some(list_read_id), reason: SafetyDeclineReason::UnprovenIndexBounds }
    );

    // 5. Mutable / aliased container via mutable_defs AND AccessMarker::Mut -> Declined(MutableOrAliasedInput)
    let mut_facts = SafetyInputFacts { mutable_defs: FxHashSet::from_iter([tensor_x]), ..SafetyInputFacts::default() };
    let report_mut_def = builder.analyze_space_extremum_safety(&cand, red_proven, &deps_proven, &mut_facts);
    assert!(matches!(
        report_mut_def.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::MutableOrAliasedInput(id), .. } if id == tensor_x
    ));

    let mut_tensor_id = DefId(230);
    let read_mut_marker = fx.index_expr(
        fx.path(mut_tensor_id, fx.mut_tensor_2x3_ty),
        fx.tuple_expr(vec![fx.int_lit(0), fx.point_field(point_def, a_sym)]),
        fx.int_ty,
    );
    let body_mut_marker = HirBlock::simple(vec![fx.return_stmt(read_mut_marker)], None, Span::default());
    let red_mut_marker = ReductionExpr { body: Some(&body_mut_marker), ..red_proven };
    let deps_mut_marker = builder
        .analyze_space_extremum_dependencies(&cand, red_mut_marker, DependencyBudget::default())
        .unwrap();
    let report_mut_marker =
        builder.analyze_space_extremum_safety(&cand, red_mut_marker, &deps_mut_marker, &SafetyInputFacts::default());
    assert!(matches!(
        report_mut_marker.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::MutableOrAliasedInput(id), .. } if id == mut_tensor_id
    ));
    assert!(builder.errors.is_empty());
}

fn eval_12_div_x_plus_y_ordinary(
    descriptor: &SpaceLoweringDescriptor,
    types: &TypeTable,
) -> Result<Option<(i128, i128, u128)>, &'static str> {
    let mut min_val: Option<i128> = None;
    let mut max_val: Option<i128> = None;
    let mut count = 0u128;
    for pos in 0..descriptor.capacity() {
        let point = descriptor
            .decode_dense_position(DensePosition(pos))
            .map_err(|_| "decode error")?;
        if !point.is_member {
            continue;
        }
        let x = point.coordinates[0].as_i128(types).ok_or("non-int x")?;
        let y = point.coordinates[1].as_i128(types).ok_or("non-int y")?;
        if x == 0 {
            return Err("division by zero");
        }
        let score = 12 / x + y;
        count += 1;
        min_val = Some(min_val.map_or(score, |m| m.min(score)));
        max_val = Some(max_val.map_or(score, |m| m.max(score)));
    }
    Ok(min_val.zip(max_val).map(|(lo, hi)| (lo, hi, count)))
}

#[test]
fn space_opt_1_4_zero_divisor_excluded_admitted_and_empty_domain() {
    let x_def = DefId(USER_DEF_ID_BASE + 12);
    let y_def = DefId(USER_DEF_ID_BASE + 13);
    let x_sym = Symbol(20);
    let y_sym = Symbol(21);
    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));

    let make_space_and_run = |space_id_offset: u32, predicate: SpacePredicateExpr| {
        let mut fx = SafetyFixture::new();
        let space_def = DefId(USER_DEF_ID_BASE + space_id_offset);
        let (space_ty, _) = register_int_space(
            &mut fx.types,
            space_def,
            vec![
                (
                    x_def,
                    x_sym,
                    SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(4),
                    ]),
                    4,
                ),
                (
                    y_def,
                    y_sym,
                    SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
                    2,
                ),
            ],
            predicate,
        );
        let source = fx.path(space_def, space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let div_expr = fx.bin(HirBinOp::Div, fx.int_lit(12), fx.point_field(point_def, x_sym), fx.int_ty);
        let div_id = div_expr.id;
        let term = fx.bin(HirBinOp::Add, div_expr, fx.point_field(point_def, y_sym), fx.int_ty);
        let body = HirBlock::simple(vec![fx.return_stmt(term)], None, Span::default());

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
        let report = builder.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        let descriptor = SpaceLoweringDescriptor::from_space_def(space_def, &fx.types)
            .unwrap()
            .unwrap();
        let ordinary = eval_12_div_x_plus_y_ordinary(&descriptor, &fx.types);
        assert!(builder.errors.is_empty());
        (report, div_id, ordinary)
    };

    // Case A: without x == 0 -> x != 0 on admitted members
    let pred_exclude_zero = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
    };
    let (report_a, div_a, ord_a) = make_space_and_run(10, pred_exclude_zero);
    assert!(!report_a.domain_empty);
    assert_eq!(report_a.admitted_member_count, Some(6));
    assert!(!report_a.can_speculate_unconditionally());
    assert!(report_a.can_reuse_under_mask());
    assert!(matches!(report_a.legality, ReuseLegality::GuardedByMaskOnly { .. }));
    assert_eq!(report_a.expr_safety.get(&div_a), Some(&ExprSafetyClass::TotalOnAdmittedMembers));
    assert_eq!(ord_a, Ok(Some((4, 14, 6))));

    // Case B: unconstrained (x = 0 is admitted) -> Declined(PotentialDivisionOrModByZero)
    let (report_b, div_b, ord_b) = make_space_and_run(11, SpacePredicateExpr::bool(true));
    assert!(!report_b.domain_empty);
    assert_eq!(report_b.admitted_member_count, Some(8));
    assert_eq!(
        report_b.legality,
        ReuseLegality::Declined {
            failing_expr: Some(div_b),
            reason: SafetyDeclineReason::PotentialDivisionOrModByZero,
        }
    );
    assert_eq!(ord_b, Err("division by zero"));

    // Case C: without x == x (domain empty) -> GuardedByMaskOnly, domain_empty == true
    let pred_empty = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Axis(0)),
    };
    let (report_c, _div_c, ord_c) = make_space_and_run(12, pred_empty);
    assert!(report_c.domain_empty);
    assert_eq!(report_c.admitted_member_count, Some(0));
    assert!(!report_c.can_speculate_unconditionally());
    assert!(report_c.can_reuse_under_mask());
    assert!(matches!(report_c.legality, ReuseLegality::GuardedByMaskOnly { .. }));
    assert_eq!(ord_c, Ok(None));
}

#[test]
fn space_opt_1_4_writes_opaque_calls_and_unproved_narrowing_decline() {
    let mut fx = SafetyFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 20);
    let a_def = DefId(USER_DEF_ID_BASE + 21);
    let a_sym = Symbol(30);
    let (space_ty, _) = register_int_space(
        &mut fx.types,
        space_def,
        vec![(
            a_def,
            a_sym,
            SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
            3,
        )],
        SpacePredicateExpr::bool(true),
    );
    let ranged_small = fx
        .types
        .ranged_int(IntPolicy::Trapping, NumericWidth::I32, 0, 10);
    let sat_u8 = fx.types.intern(Type::SaturatingWord(NumericWidth::U8));

    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
    let baseline_body = HirBlock::simple(vec![fx.return_stmt(fx.int_lit(1))], None, Span::default());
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

    let builder = FunctionBuilder::new(&fx.types);
    let cand = builder
        .discover_space_extremum_candidate(baseline_red)
        .unwrap();
    let empty_deps = builder
        .analyze_space_extremum_dependencies(&cand, baseline_red, DependencyBudget::default())
        .unwrap();

    // 1. Outer write / assignment -> EffectfulOperation
    let outer_var = DefId(300);
    let assign_expr = fx.expr(
        HirExpressionKind::Assign(Box::new(fx.path(outer_var, fx.int_ty)), Box::new(fx.int_lit(9))),
        Some(fx.int_ty),
    );
    let assign_id = assign_expr.id;
    let assign_body = HirBlock::simple(
        vec![
            HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(assign_expr), span: Span::default() },
            fx.return_stmt(fx.int_lit(1)),
        ],
        None,
        Span::default(),
    );
    let assign_red = ReductionExpr { body: Some(&assign_body), ..baseline_red };
    let report_assign =
        builder.analyze_space_extremum_safety(&cand, assign_red, &empty_deps, &SafetyInputFacts::default());
    assert_eq!(
        report_assign.legality,
        ReuseLegality::Declined { failing_expr: Some(assign_id), reason: SafetyDeclineReason::EffectfulOperation }
    );
    assert!(builder.errors.is_empty());

    // 2. Opaque unknown call -> OpaqueOrUnprovenCall
    let unknown_fn = DefId(310);
    let opaque_call = fx.call(unknown_fn, vec![fx.point_field(point_def, a_sym)], fx.int_ty);
    let opaque_id = opaque_call.id;
    let opaque_body = HirBlock::simple(vec![fx.return_stmt(opaque_call)], None, Span::default());
    let opaque_red = ReductionExpr { body: Some(&opaque_body), ..baseline_red };
    let report_opaque =
        builder.analyze_space_extremum_safety(&cand, opaque_red, &empty_deps, &SafetyInputFacts::default());
    assert_eq!(
        report_opaque.legality,
        ReuseLegality::Declined {
            failing_expr: Some(opaque_id),
            reason: SafetyDeclineReason::OpaqueOrUnprovenCall(Some(unknown_fn)),
        }
    );
    assert!(builder.errors.is_empty());

    // 3. Unproved narrowing stores (i64 -> u8, i64 -> RangedInt[0..10], i64 -> SaturatingWord<u8>)
    let huge_src = fx.bin(HirBinOp::Mul, fx.point_field(point_def, a_sym), fx.int_lit(1000), fx.int_ty);
    for target_ty in [fx.u8_ty, ranged_small, sat_u8] {
        let conv = fx.expr(
            HirExpressionKind::Conversion {
                source: Box::new(huge_src.clone()),
                target: HirConversionTarget::Type(target_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            Some(target_ty),
        );
        let conv_id = conv.id;
        let conv_body = HirBlock::simple(vec![fx.return_stmt(conv)], None, Span::default());
        let conv_red = ReductionExpr { body: Some(&conv_body), ..baseline_red };
        let conv_deps = builder
            .analyze_space_extremum_dependencies(&cand, conv_red, DependencyBudget::default())
            .unwrap();
        let report_conv =
            builder.analyze_space_extremum_safety(&cand, conv_red, &conv_deps, &SafetyInputFacts::default());
        assert_eq!(
            report_conv.legality,
            ReuseLegality::Declined {
                failing_expr: Some(conv_id),
                reason: SafetyDeclineReason::PotentialArithmeticOverflow,
            }
        );
        assert!(builder.errors.is_empty());
    }

    // 4. Float-to-int conversion without proof -> PotentialArithmeticOverflow
    let float_src = fx.expr(HirExpressionKind::Literal(HirLiteral::Float(1.5)), Some(fx.float_ty));
    let float_conv = fx.expr(
        HirExpressionKind::Conversion {
            source: Box::new(float_src),
            target: HirConversionTarget::Type(fx.int_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(fx.int_ty),
    );
    let float_conv_id = float_conv.id;
    let float_body = HirBlock::simple(vec![fx.return_stmt(float_conv)], None, Span::default());
    let float_red = ReductionExpr { body: Some(&float_body), ..baseline_red };
    let float_deps = builder
        .analyze_space_extremum_dependencies(&cand, float_red, DependencyBudget::default())
        .unwrap();
    let report_float =
        builder.analyze_space_extremum_safety(&cand, float_red, &float_deps, &SafetyInputFacts::default());
    assert_eq!(
        report_float.legality,
        ReuseLegality::Declined {
            failing_expr: Some(float_conv_id),
            reason: SafetyDeclineReason::PotentialArithmeticOverflow,
        }
    );
    assert!(builder.errors.is_empty());

    // 5. Deref -> PotentialNullDeref
    let deref_expr = fx.expr(
        HirExpressionKind::Deref(Box::new(fx.point_field(point_def, a_sym))),
        Some(fx.int_ty),
    );
    let deref_id = deref_expr.id;
    let deref_body = HirBlock::simple(vec![fx.return_stmt(deref_expr)], None, Span::default());
    let deref_red = ReductionExpr { body: Some(&deref_body), ..baseline_red };
    let report_deref =
        builder.analyze_space_extremum_safety(&cand, deref_red, &empty_deps, &SafetyInputFacts::default());
    assert_eq!(
        report_deref.legality,
        ReuseLegality::Declined { failing_expr: Some(deref_id), reason: SafetyDeclineReason::PotentialNullDeref }
    );
    assert!(builder.errors.is_empty());

    // 6. Proven-in-range narrowing (a in [0, 1, 2] converted i64 -> u8) -> SpeculatableUnconditionally
    let safe_conv = fx.expr(
        HirExpressionKind::Conversion {
            source: Box::new(fx.point_field(point_def, a_sym)),
            target: HirConversionTarget::Type(fx.u8_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(fx.u8_ty),
    );
    let safe_body = HirBlock::simple(vec![fx.return_stmt(safe_conv)], None, Span::default());
    let safe_red = ReductionExpr { body: Some(&safe_body), ..baseline_red };
    let safe_deps = builder
        .analyze_space_extremum_dependencies(&cand, safe_red, DependencyBudget::default())
        .unwrap();
    let report_safe = builder.analyze_space_extremum_safety(&cand, safe_red, &safe_deps, &SafetyInputFacts::default());
    assert_eq!(report_safe.legality, ReuseLegality::SpeculatableUnconditionally);
    assert!(report_safe.can_speculate_unconditionally());

    // 7. Verify ordinary lowering is untouched
    let mut builder_analyzed = FunctionBuilder::new(&fx.types);
    let entry_a = builder_analyzed.fresh_block(Span::default());
    builder_analyzed.switch_to(entry_a);
    let _declined =
        builder_analyzed.analyze_space_extremum_safety(&cand, opaque_red, &empty_deps, &SafetyInputFacts::default());
    assert!(builder_analyzed.errors.is_empty());

    let mut builder_plain = FunctionBuilder::new(&fx.types);
    let entry_b = builder_plain.fresh_block(Span::default());
    builder_plain.switch_to(entry_b);
    let lower_a = builder_analyzed.lower_reduction_expr(baseline_red);
    let lower_b = builder_plain.lower_reduction_expr(baseline_red);
    assert!(lower_a.is_some());
    assert_eq!(lower_a, lower_b);
    assert_eq!(builder_analyzed.errors, builder_plain.errors);
    assert_eq!(builder_analyzed.temps, builder_plain.temps);
}

#[test]
fn space_opt_1_4_dials_score_helper_and_branch_guard_propagation() {
    let mut fx = SafetyFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 30);
    let a_def = DefId(USER_DEF_ID_BASE + 31);
    let b_def = DefId(USER_DEF_ID_BASE + 32);
    let c_def = DefId(USER_DEF_ID_BASE + 33);
    let a_sym = Symbol(40);
    let b_sym = Symbol(41);
    let c_sym = Symbol(42);
    let (space_ty, _) = register_int_space(
        &mut fx.types,
        space_def,
        vec![
            (
                a_def,
                a_sym,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
                3,
            ),
            (
                b_def,
                b_sym,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(3)]),
                3,
            ),
            (
                c_def,
                c_sym,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );

    // Dials score(a, b, c) helper: u = a + b + c - 4; v = 2*a - b + 2*c - 1; return u*u + v*v
    let pa = DefId(401);
    let pb = DefId(402);
    let pc = DefId(403);
    let u_def = DefId(404);
    let v_def = DefId(405);
    let p_a = fx.path(pa, fx.int_ty);
    let p_b = fx.path(pb, fx.int_ty);
    let p_c = fx.path(pc, fx.int_ty);
    let u_init = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(HirBinOp::Add, p_a.clone(), p_b.clone(), fx.int_ty),
            p_c.clone(),
            fx.int_ty,
        ),
        fx.int_lit(4),
        fx.int_ty,
    );
    let v_init = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(
                HirBinOp::Sub,
                fx.bin(HirBinOp::Mul, fx.int_lit(2), p_a, fx.int_ty),
                p_b,
                fx.int_ty,
            ),
            fx.bin(HirBinOp::Mul, fx.int_lit(2), p_c, fx.int_ty),
            fx.int_ty,
        ),
        fx.int_lit(1),
        fx.int_ty,
    );
    let score_ret = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Mul, fx.path(u_def, fx.int_ty), fx.path(u_def, fx.int_ty), fx.int_ty),
        fx.bin(HirBinOp::Mul, fx.path(v_def, fx.int_ty), fx.path(v_def, fx.int_ty), fx.int_ty),
        fx.int_ty,
    );
    let score_fn = make_pure_function(
        Symbol(410),
        vec![
            (pa, a_sym, fx.int_ty, HirParamMode::Owned),
            (pb, b_sym, fx.int_ty, HirParamMode::Owned),
            (pc, c_sym, fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        HirBlock::simple(
            vec![
                fx.local_stmt(u_def, Symbol(404), fx.int_ty, u_init),
                fx.local_stmt(v_def, Symbol(405), fx.int_ty, v_init),
                fx.return_stmt(score_ret),
            ],
            None,
            Span::default(),
        ),
    );
    let score_def = DefId(410);

    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.int_ty);

    let call_score = fx.call(
        score_def,
        vec![
            fx.point_field(point_def, a_sym),
            fx.point_field(point_def, b_sym),
            fx.point_field(point_def, c_sym),
        ],
        fx.int_ty,
    );
    let dials_body = HirBlock::simple(vec![fx.return_stmt(call_score)], None, Span::default());

    let mut builder = FunctionBuilder::new(&fx.types);
    builder
        .context
        .frozen_mut()
        .local_functions
        .insert(score_def, &score_fn);
    let dials_red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&dials_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let dials_cand = builder
        .discover_space_extremum_candidate(dials_red)
        .unwrap();
    let dials_deps = builder
        .analyze_space_extremum_dependencies(&dials_cand, dials_red, DependencyBudget::default())
        .unwrap();
    let dials_report =
        builder.analyze_space_extremum_safety(&dials_cand, dials_red, &dials_deps, &SafetyInputFacts::default());
    assert_eq!(dials_report.legality, ReuseLegality::SpeculatableUnconditionally);
    assert!(dials_report.can_speculate_unconditionally());

    // Branch guard: if p.a != 0 { 12 / p.a } else { 0 } where a = 0 is admitted.
    // Division is safe when reached (TotalOnAdmittedMembers), NOT Total over the dense box.
    let cond = fx.bin(HirBinOp::NotEq, fx.point_field(point_def, a_sym), fx.int_lit(0), fx.bool_ty);
    let guarded_div = fx.bin(HirBinOp::Div, fx.int_lit(12), fx.point_field(point_def, a_sym), fx.int_ty);
    let guarded_div_id = guarded_div.id;
    let if_expr = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(cond),
            then_block: HirBlock::simple(vec![], Some(Box::new(guarded_div)), Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(fx.int_lit(0))), Span::default())),
        },
        Some(fx.int_ty),
    );
    let guard_body = HirBlock::simple(vec![fx.return_stmt(if_expr)], None, Span::default());
    let guard_red = ReductionExpr { body: Some(&guard_body), ..dials_red };
    let guard_deps = builder
        .analyze_space_extremum_dependencies(&dials_cand, guard_red, DependencyBudget::default())
        .unwrap();
    let guard_report =
        builder.analyze_space_extremum_safety(&dials_cand, guard_red, &guard_deps, &SafetyInputFacts::default());
    assert!(!guard_report.can_speculate_unconditionally());
    assert!(guard_report.can_reuse_under_mask());
    assert_eq!(
        guard_report.expr_safety.get(&guarded_div_id),
        Some(&ExprSafetyClass::TotalOnAdmittedMembers)
    );
    assert!(matches!(guard_report.legality, ReuseLegality::GuardedByMaskOnly { .. }));

    // Unrelated condition (if p.b != 0 { 12 / p.a } else { 0 }) still admits a = 0 -> Declined!
    let bad_cond = fx.bin(HirBinOp::NotEq, fx.point_field(point_def, b_sym), fx.int_lit(0), fx.bool_ty);
    let bad_div = fx.bin(HirBinOp::Div, fx.int_lit(12), fx.point_field(point_def, a_sym), fx.int_ty);
    let bad_div_id = bad_div.id;
    let bad_if = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(bad_cond),
            then_block: HirBlock::simple(vec![], Some(Box::new(bad_div)), Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(fx.int_lit(0))), Span::default())),
        },
        Some(fx.int_ty),
    );
    let bad_guard_body = HirBlock::simple(vec![fx.return_stmt(bad_if)], None, Span::default());
    let bad_guard_red = ReductionExpr { body: Some(&bad_guard_body), ..dials_red };
    let bad_guard_deps = builder
        .analyze_space_extremum_dependencies(&dials_cand, bad_guard_red, DependencyBudget::default())
        .unwrap();
    let bad_guard_report = builder.analyze_space_extremum_safety(
        &dials_cand,
        bad_guard_red,
        &bad_guard_deps,
        &SafetyInputFacts::default(),
    );
    assert_eq!(
        bad_guard_report.legality,
        ReuseLegality::Declined {
            failing_expr: Some(bad_div_id),
            reason: SafetyDeclineReason::PotentialDivisionOrModByZero,
        }
    );
    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_1_4_carrier_overflow_range_and_marked_mut_soundness() {
    let mut fx = SafetyFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 40);
    let a_def = DefId(USER_DEF_ID_BASE + 41);
    let a_sym = Symbol(50);
    let (space_ty, _) = register_int_space(
        &mut fx.types,
        space_def,
        vec![(
            a_def,
            a_sym,
            SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(i128::from(i64::MAX))]),
            1,
        )],
        SpacePredicateExpr::bool(true),
    );
    let small_space_def = DefId(USER_DEF_ID_BASE + 42);
    let sa_def = DefId(USER_DEF_ID_BASE + 43);
    let (small_space_ty, _) = register_int_space(
        &mut fx.types,
        small_space_def,
        vec![(
            sa_def,
            a_sym,
            SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
            3,
        )],
        SpacePredicateExpr::bool(true),
    );
    let wrap_i64_ty = fx.types.intern(Type::ModularWord(NumericWidth::I64));

    let point_def = DefId(100);
    let binding = (point_def, Symbol(1));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
    let builder = FunctionBuilder::new(&fx.types);

    // 1a. Finite carrier overflow: 12 / ((p.a + 1) + (p.a + 1)) with p.a = i64::MAX must decline.
    let add_one_1 = fx.bin(HirBinOp::Add, fx.point_field(point_def, a_sym), fx.int_lit(1), fx.int_ty);
    let add_one_2 = fx.bin(HirBinOp::Add, fx.point_field(point_def, a_sym), fx.int_lit(1), fx.int_ty);
    let sum_ov = fx.bin(HirBinOp::Add, add_one_1, add_one_2, fx.int_ty);
    let div_ov = fx.bin(HirBinOp::Div, fx.int_lit(12), sum_ov, fx.int_ty);
    let body_ov = HirBlock::simple(vec![fx.return_stmt(div_ov)], None, Span::default());
    let red_ov = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_ov),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let cand_ov = builder.discover_space_extremum_candidate(red_ov).unwrap();
    let deps_ov = builder
        .analyze_space_extremum_dependencies(&cand_ov, red_ov, DependencyBudget::default())
        .unwrap();
    let report_ov = builder.analyze_space_extremum_safety(&cand_ov, red_ov, &deps_ov, &SafetyInputFacts::default());
    assert!(matches!(
        report_ov.legality,
        ReuseLegality::Declined {
            reason: SafetyDeclineReason::PotentialArithmeticOverflow
                | SafetyDeclineReason::PotentialDivisionOrModByZero,
            ..
        }
    ));
    assert!(!report_ov.can_speculate_unconditionally());

    // 1b. Wrapping carrier overflow: out-of-range interval must NOT remain nonzero for division!
    let wrap_add_1 = fx.bin(HirBinOp::Add, fx.point_field(point_def, a_sym), fx.int_lit(1), wrap_i64_ty);
    let wrap_add_2 = fx.bin(HirBinOp::Add, fx.point_field(point_def, a_sym), fx.int_lit(1), wrap_i64_ty);
    let wrap_sum = fx.bin(HirBinOp::Add, wrap_add_1, wrap_add_2, wrap_i64_ty);
    let wrap_div = fx.bin(HirBinOp::Div, fx.int_lit(12), wrap_sum, wrap_i64_ty);
    let wrap_div_id = wrap_div.id;
    let body_wrap = HirBlock::simple(vec![fx.return_stmt(wrap_div)], None, Span::default());
    let red_wrap = ReductionExpr { body: Some(&body_wrap), ..red_ov };
    let deps_wrap = builder
        .analyze_space_extremum_dependencies(&cand_ov, red_wrap, DependencyBudget::default())
        .unwrap();
    let report_wrap =
        builder.analyze_space_extremum_safety(&cand_ov, red_wrap, &deps_wrap, &SafetyInputFacts::default());
    assert_eq!(
        report_wrap.legality,
        ReuseLegality::Declined {
            failing_expr: Some(wrap_div_id),
            reason: SafetyDeclineReason::PotentialDivisionOrModByZero,
        }
    );

    // 2a. Unknown-scalar plain-int arithmetic k * k must decline with PotentialArithmeticOverflow.
    let small_source = fx.path(small_space_def, small_space_ty);
    let small_shell = fx.reduction_shell(HirReductionOp::Min, &small_source, fx.int_ty);
    let k_def = DefId(500);
    let plain_k_sq = fx.bin(HirBinOp::Mul, fx.path(k_def, fx.int_ty), fx.path(k_def, fx.int_ty), fx.int_ty);
    let plain_k_sq_id = plain_k_sq.id;
    let body_plain_k_sq = HirBlock::simple(vec![fx.return_stmt(plain_k_sq)], None, Span::default());
    let red_plain_k_sq = ReductionExpr {
        op: HirReductionOp::Min,
        source: &small_source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_plain_k_sq),
        identity: None,
        conversion: None,
        expr: &small_shell,
    };
    let cand_small = builder
        .discover_space_extremum_candidate(red_plain_k_sq)
        .unwrap();
    let deps_plain_k_sq = builder
        .analyze_space_extremum_dependencies(&cand_small, red_plain_k_sq, DependencyBudget::default())
        .unwrap();
    let report_plain_k_sq = builder.analyze_space_extremum_safety(
        &cand_small,
        red_plain_k_sq,
        &deps_plain_k_sq,
        &SafetyInputFacts::default(),
    );
    assert_eq!(
        report_plain_k_sq.legality,
        ReuseLegality::Declined {
            failing_expr: Some(plain_k_sq_id),
            reason: SafetyDeclineReason::PotentialArithmeticOverflow,
        }
    );

    // 2b. if k != 0 { 12 / (k * k) } on unknown plain i64 declines on the unproven Mul overflow first.
    let k_ne_zero = fx.bin(HirBinOp::NotEq, fx.path(k_def, fx.int_ty), fx.int_lit(0), fx.bool_ty);
    let k_sq = fx.bin(HirBinOp::Mul, fx.path(k_def, fx.int_ty), fx.path(k_def, fx.int_ty), fx.int_ty);
    let k_sq_id = k_sq.id;
    let div_k_sq = fx.bin(HirBinOp::Div, fx.int_lit(12), k_sq, fx.int_ty);
    let if_k = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(k_ne_zero),
            then_block: HirBlock::simple(vec![], Some(Box::new(div_k_sq)), Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(fx.int_lit(0))), Span::default())),
        },
        Some(fx.int_ty),
    );
    let body_k = HirBlock::simple(vec![fx.return_stmt(if_k)], None, Span::default());
    let red_k = ReductionExpr { body: Some(&body_k), ..red_plain_k_sq };
    let deps_k = builder
        .analyze_space_extremum_dependencies(&cand_small, red_k, DependencyBudget::default())
        .unwrap();
    let report_k = builder.analyze_space_extremum_safety(&cand_small, red_k, &deps_k, &SafetyInputFacts::default());
    assert_eq!(
        report_k.legality,
        ReuseLegality::Declined {
            failing_expr: Some(k_sq_id),
            reason: SafetyDeclineReason::PotentialArithmeticOverflow,
        }
    );

    // 2c. Wrapping ModularWord(I64): if k != 0 { 12 / (k * k) } still declines with PotentialDivisionOrModByZero
    // because combine_mul drops nonzero when interval is None (k = 1 << 32 has k*k == 0 mod 2^64).
    let wrap_k_ne_zero = fx.bin(HirBinOp::NotEq, fx.path(k_def, wrap_i64_ty), fx.int_lit(0), fx.bool_ty);
    let wrap_k_sq = fx.bin(
        HirBinOp::Mul,
        fx.path(k_def, wrap_i64_ty),
        fx.path(k_def, wrap_i64_ty),
        wrap_i64_ty,
    );
    let wrap_div_k_sq = fx.bin(HirBinOp::Div, fx.int_lit(12), wrap_k_sq, wrap_i64_ty);
    let wrap_div_k_sq_id = wrap_div_k_sq.id;
    let wrap_if_k = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(wrap_k_ne_zero),
            then_block: HirBlock::simple(vec![], Some(Box::new(wrap_div_k_sq)), Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(fx.int_lit(0))), Span::default())),
        },
        Some(wrap_i64_ty),
    );
    let body_wrap_k = HirBlock::simple(vec![fx.return_stmt(wrap_if_k)], None, Span::default());
    let red_wrap_k = ReductionExpr { body: Some(&body_wrap_k), ..red_plain_k_sq };
    let deps_wrap_k = builder
        .analyze_space_extremum_dependencies(&cand_small, red_wrap_k, DependencyBudget::default())
        .unwrap();
    let report_wrap_k =
        builder.analyze_space_extremum_safety(&cand_small, red_wrap_k, &deps_wrap_k, &SafetyInputFacts::default());
    assert_eq!(
        report_wrap_k.legality,
        ReuseLegality::Declined {
            failing_expr: Some(wrap_div_k_sq_id),
            reason: SafetyDeclineReason::PotentialDivisionOrModByZero,
        }
    );

    // 3a. Range with dynamic unproven step must decline.
    let step_def = DefId(510);
    let dyn_range = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(0)),
            end: Box::new(fx.int_lit(2)),
            step: Some(Box::new(fx.path(step_def, fx.int_ty))),
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Unknown,
        },
        Some(fx.int_ty),
    );
    let dyn_range_id = dyn_range.id;
    let row_var = DefId(511);
    let tensor_x = DefId(512);
    let read_x = fx.index_expr(
        fx.path(tensor_x, fx.tensor_2x3_ty),
        fx.tuple_expr(vec![fx.path(row_var, fx.int_ty), fx.point_field(point_def, a_sym)]),
        fx.int_ty,
    );
    let sum_dyn_step = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(dyn_range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(511))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(read_x.clone())], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let body_dyn_step = HirBlock::simple(vec![fx.return_stmt(sum_dyn_step)], None, Span::default());
    let red_dyn_step = ReductionExpr { body: Some(&body_dyn_step), ..red_k };
    let deps_dyn_step = builder
        .analyze_space_extremum_dependencies(&cand_small, red_dyn_step, DependencyBudget::default())
        .unwrap();
    let report_dyn_step =
        builder.analyze_space_extremum_safety(&cand_small, red_dyn_step, &deps_dyn_step, &SafetyInputFacts::default());
    assert_eq!(
        report_dyn_step.legality,
        ReuseLegality::Declined {
            failing_expr: Some(dyn_range_id),
            reason: SafetyDeclineReason::PotentialArithmeticOverflow,
        }
    );

    // 3b. Descending range 5..0 (start > end) must NOT fabricate an empty proof!
    let bad_desc_range = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(5)),
            end: Box::new(fx.int_lit(0)),
            step: None,
            implied_start: false,
            descending: true,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        Some(fx.int_ty),
    );
    let read_oob_desc = fx.index_expr(
        fx.path(tensor_x, fx.tensor_2x3_ty),
        fx.tuple_expr(vec![fx.path(row_var, fx.int_ty), fx.point_field(point_def, a_sym)]),
        fx.int_ty,
    );
    let read_oob_desc_id = read_oob_desc.id;
    let sum_bad_desc = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(bad_desc_range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(511))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(read_oob_desc)], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let body_bad_desc = HirBlock::simple(vec![fx.return_stmt(sum_bad_desc)], None, Span::default());
    let red_bad_desc = ReductionExpr { body: Some(&body_bad_desc), ..red_k };
    let deps_bad_desc = builder
        .analyze_space_extremum_dependencies(&cand_small, red_bad_desc, DependencyBudget::default())
        .unwrap();
    let report_bad_desc =
        builder.analyze_space_extremum_safety(&cand_small, red_bad_desc, &deps_bad_desc, &SafetyInputFacts::default());
    assert_eq!(
        report_bad_desc.legality,
        ReuseLegality::Declined {
            failing_expr: Some(read_oob_desc_id),
            reason: SafetyDeclineReason::UnprovenIndexBounds,
        }
    );

    // 4. Marked { marker: Mut, expr: X }[0, p.a] declines with MutableOrAliasedInput(X).
    let marked_base = fx.expr(
        HirExpressionKind::Marked { marker: HirArgMarker::Mut, expr: Box::new(fx.path(tensor_x, fx.tensor_2x3_ty)) },
        Some(fx.tensor_2x3_ty),
    );
    let marked_idx = fx.index_expr(
        marked_base,
        fx.tuple_expr(vec![fx.int_lit(0), fx.point_field(point_def, a_sym)]),
        fx.int_ty,
    );
    let body_marked = HirBlock::simple(vec![fx.return_stmt(marked_idx)], None, Span::default());
    let red_marked = ReductionExpr { body: Some(&body_marked), ..red_k };
    let report_marked =
        builder.analyze_space_extremum_safety(&cand_small, red_marked, &deps_bad_desc, &SafetyInputFacts::default());
    assert!(matches!(
        report_marked.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::MutableOrAliasedInput(id), .. } if id == tensor_x
    ));
    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_1_4_pure_helper_captured_tensor_arg_proven_and_mut_declines() {
    let mut fx = SafetyFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 50);
    let a_def = DefId(USER_DEF_ID_BASE + 51);
    let a_sym = Symbol(70);
    let (space_ty, _) = register_int_space(
        &mut fx.types,
        space_def,
        vec![(
            a_def,
            a_sym,
            SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(3),
                inclusive: false,
                step: 1,
            },
            3,
        )],
        SpacePredicateExpr::bool(true),
    );

    let i16_ty = fx.types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let d2 = fx.types.intern_index(IndexExpr::Literal(2));
    let d3 = fx.types.intern_index(IndexExpr::Literal(3));
    let shape_2x3 = fx.types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
    let tensor_i16_2x3 = fx.types.tensor_with_shape(i16_ty, shape_2x3);

    // Pure helper inner_helper(tensor<i16, [2, 3]> t, signed idx) -> signed
    let ih_t = DefId(601);
    let ih_i = DefId(602);
    let row_var = DefId(603);
    let range_0_2 = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(0)),
            end: Box::new(fx.int_lit(2)),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        Some(fx.int_ty),
    );
    let read_t = fx.index_expr(
        fx.path(ih_t, tensor_i16_2x3),
        fx.tuple_expr(vec![fx.path(row_var, fx.int_ty), fx.path(ih_i, fx.int_ty)]),
        i16_ty,
    );
    let sum_expr = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(range_0_2),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((row_var, Symbol(71))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(read_t)], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let inner_fn = make_pure_function(
        Symbol(72),
        vec![
            (ih_t, Symbol(73), tensor_i16_2x3, HirParamMode::Owned),
            (ih_i, Symbol(74), fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default()),
    );
    let inner_def = DefId(610);

    // Transitive outer pure helper outer_helper(tensor<i16, [2, 3]> t, signed idx) -> inner_helper(t, idx)
    let oh_t = DefId(611);
    let oh_i = DefId(612);
    let fwd_call = fx.call(
        inner_def,
        vec![fx.path(oh_t, tensor_i16_2x3), fx.path(oh_i, fx.int_ty)],
        fx.int_ty,
    );
    let outer_fn = make_pure_function(
        Symbol(75),
        vec![
            (oh_t, Symbol(76), tensor_i16_2x3, HirParamMode::Owned),
            (oh_i, Symbol(77), fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fwd_call)], None, Span::default()),
    );
    let outer_def = DefId(620);

    let caller_tensor = DefId(630);
    let point_def = DefId(631);
    let binding = (point_def, Symbol(78));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.int_ty);

    let call_ro = fx.call(
        outer_def,
        vec![fx.path(caller_tensor, tensor_i16_2x3), fx.point_field(point_def, a_sym)],
        fx.int_ty,
    );
    let body_ro = HirBlock::simple(vec![fx.return_stmt(call_ro)], None, Span::default());

    let mut builder = FunctionBuilder::new(&fx.types);
    builder
        .context
        .frozen_mut()
        .local_functions
        .insert(inner_def, &inner_fn);
    builder
        .context
        .frozen_mut()
        .local_functions
        .insert(outer_def, &outer_fn);

    let red_ro = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_ro),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let cand = builder.discover_space_extremum_candidate(red_ro).unwrap();
    let deps_ro = builder
        .analyze_space_extremum_dependencies(&cand, red_ro, DependencyBudget::default())
        .unwrap();
    let report_ro = builder.analyze_space_extremum_safety(&cand, red_ro, &deps_ro, &SafetyInputFacts::default());
    assert_eq!(report_ro.legality, ReuseLegality::SpeculatableUnconditionally);
    assert!(matches!(
        report_ro.captured_inputs.get(&caller_tensor),
        Some(InputStability::ProvenReadOnlyContainer { extents }) if extents == &[2, 3]
    ));

    // Mutable tensor argument must still decline with MutableOrAliasedInput(mut_tensor).
    let mut_tensor = DefId(632);
    let call_mut = fx.call(
        inner_def,
        vec![fx.path(mut_tensor, tensor_i16_2x3), fx.point_field(point_def, a_sym)],
        fx.int_ty,
    );
    let body_mut = HirBlock::simple(vec![fx.return_stmt(call_mut)], None, Span::default());
    let red_mut = ReductionExpr { body: Some(&body_mut), ..red_ro };
    let deps_mut = builder
        .analyze_space_extremum_dependencies(&cand, red_mut, DependencyBudget::default())
        .unwrap();
    let mut mut_facts = SafetyInputFacts::default();
    mut_facts.mutable_defs.insert(mut_tensor);
    let report_mut = builder.analyze_space_extremum_safety(&cand, red_mut, &deps_mut, &mut_facts);
    assert!(matches!(
        report_mut.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::MutableOrAliasedInput(id), .. } if id == mut_tensor
    ));

    // Field projection passed as helper argument (obj.field) must NOT be bound as CapturedTensor.
    let field_arg = fx.expr(
        HirExpressionKind::Field(Box::new(fx.path(caller_tensor, tensor_i16_2x3)), Symbol(79)),
        Some(tensor_i16_2x3),
    );
    let call_field_arg = fx.call(inner_def, vec![field_arg, fx.point_field(point_def, a_sym)], fx.int_ty);
    let body_field_arg = HirBlock::simple(vec![fx.return_stmt(call_field_arg)], None, Span::default());
    let red_field_arg = ReductionExpr { body: Some(&body_field_arg), ..red_ro };
    let deps_field_arg = builder
        .analyze_space_extremum_dependencies(&cand, red_field_arg, DependencyBudget::default())
        .unwrap();
    let report_field_arg =
        builder.analyze_space_extremum_safety(&cand, red_field_arg, &deps_field_arg, &SafetyInputFacts::default());
    assert!(matches!(
        report_field_arg.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::UnprovenIndexBounds, .. }
    ));

    // Field projection on a CapturedTensor parameter (param.field[...]) must decline cleanly.
    let fh_t = DefId(633);
    let fh_i = DefId(634);
    let fh_row = DefId(635);
    let fh_range = fx.expr(
        HirExpressionKind::Range {
            start: Box::new(fx.int_lit(0)),
            end: Box::new(fx.int_lit(2)),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        Some(fx.int_ty),
    );
    let fh_base_field = fx.expr(
        HirExpressionKind::Field(Box::new(fx.path(fh_t, tensor_i16_2x3)), Symbol(80)),
        Some(tensor_i16_2x3),
    );
    let fh_read = fx.index_expr(
        fh_base_field,
        fx.tuple_expr(vec![fx.path(fh_row, fx.int_ty), fx.path(fh_i, fx.int_ty)]),
        i16_ty,
    );
    let fh_sum = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(fh_range),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((fh_row, Symbol(81))),
            filter: None,
            body: Some(HirBlock::simple(vec![fx.return_stmt(fh_read)], None, Span::default())),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.int_ty),
    );
    let field_index_fn = make_pure_function(
        Symbol(82),
        vec![
            (fh_t, Symbol(83), tensor_i16_2x3, HirParamMode::Owned),
            (fh_i, Symbol(84), fx.int_ty, HirParamMode::Owned),
        ],
        fx.int_ty,
        HirBlock::simple(vec![fx.return_stmt(fh_sum)], None, Span::default()),
    );
    let field_index_def = DefId(636);
    builder
        .context
        .frozen_mut()
        .local_functions
        .insert(field_index_def, &field_index_fn);
    let call_field_idx = fx.call(
        field_index_def,
        vec![fx.path(caller_tensor, tensor_i16_2x3), fx.point_field(point_def, a_sym)],
        fx.int_ty,
    );
    let body_field_idx = HirBlock::simple(vec![fx.return_stmt(call_field_idx)], None, Span::default());
    let red_field_idx = ReductionExpr { body: Some(&body_field_idx), ..red_ro };
    let deps_field_idx = builder
        .analyze_space_extremum_dependencies(&cand, red_field_idx, DependencyBudget::default())
        .unwrap();
    let report_field_idx =
        builder.analyze_space_extremum_safety(&cand, red_field_idx, &deps_field_idx, &SafetyInputFacts::default());
    assert!(matches!(
        report_field_idx.legality,
        ReuseLegality::Declined { reason: SafetyDeclineReason::UnprovenIndexBounds, .. }
    ));

    assert!(builder.errors.is_empty());
}
