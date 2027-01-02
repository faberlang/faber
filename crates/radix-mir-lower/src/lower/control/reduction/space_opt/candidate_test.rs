use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFilumDirective, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::space::SpaceMappingSpec;
use radix_types::{
    FloatPolicy, IndexExpr, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceDomainSpec, SpacePredicateExpr, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};

struct DialsFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    float_ty: TypeId,
    int_ty: TypeId,
    a_id: DefId,
    b_id: DefId,
    c_id: DefId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
}

impl DialsFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let float_ty = types.primitive(Primitive::Float);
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
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        Self { types, space_def_id, space_ty, point_ty, float_ty, int_ty, a_id, b_id, c_id, a_sym, b_sym, c_sym }
    }

    fn space_source(&self, id: u32) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(self.space_def_id),
            ty: Some(self.space_ty),
            span: Span::default(),
        }
    }

    fn float_return_body(&self, id: u32) -> HirBlock {
        let value = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Float(1.5)),
            ty: Some(self.float_ty),
            span: Span::default(),
        };
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(id + 1),
                kind: HirStatementKind::Return(Some(value)),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )
    }

    fn reduction_expr(&self, id: u32, op: HirReductionOp, result_ty: TypeId, mutable: bool) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Reduction {
                op,
                source: Box::new(self.space_source(id + 1)),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                mutable,
                prelude: Vec::new(),
                raw_binding: None,
            },
            ty: Some(result_ty),
            span: Span::default(),
        }
    }
}

#[test]
fn space_opt_1_1_dials_min_max_argmin_argmax() {
    let mut fixture = DialsFixture::new();
    let opt_float = fixture.types.option(fixture.float_ty);
    let source = fixture.space_source(1);
    let body = fixture.float_return_body(2);
    let binding = (DefId(100), Symbol(1));
    let builder = FunctionBuilder::new(&fixture.types);

    for (op, expected_op, expected_dir, is_arg, result_ty, expected_result_policy) in [
        (
            HirReductionOp::Min,
            SpaceExtremumOp::Min,
            ExtremumDirection::Min,
            false,
            fixture.float_ty,
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false },
        ),
        (
            HirReductionOp::Max,
            SpaceExtremumOp::Max,
            ExtremumDirection::Max,
            false,
            opt_float,
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false },
        ),
        (
            HirReductionOp::ArgMin,
            SpaceExtremumOp::ArgMin,
            ExtremumDirection::Min,
            true,
            fixture.point_ty,
            NumericArithmeticPolicy::Other(fixture.point_ty),
        ),
        (
            HirReductionOp::ArgMax,
            SpaceExtremumOp::ArgMax,
            ExtremumDirection::Max,
            true,
            fixture.point_ty,
            NumericArithmeticPolicy::Other(fixture.point_ty),
        ),
    ] {
        let expr = fixture.reduction_expr(10, op, result_ty, false);
        let candidate = builder
            .discover_space_extremum_candidate(ReductionExpr {
                op,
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
                expr: &expr,
            })
            .unwrap();
        assert_eq!(candidate.op, expected_op);
        assert_eq!(candidate.op.is_arg_extremum(), is_arg);
        assert_eq!(candidate.op.direction(), expected_dir);
        assert_eq!(candidate.space_def_id, fixture.space_def_id);
        assert_eq!(candidate.extents(), vec![3, 3, 2]);
        assert_eq!(candidate.axis_ids(), vec![fixture.a_id, fixture.b_id, fixture.c_id]);
        assert_eq!(candidate.capacity, 18);
        assert_eq!(candidate.axes[0].stride, 6);
        assert_eq!(candidate.axes[1].stride, 2);
        assert_eq!(candidate.axes[2].stride, 1);
        assert_eq!(candidate.membership.predicate, SpaceMembershipPredicate::Unconstrained);
        assert_eq!(
            candidate.comparison_policy,
            SpaceComparisonPolicy {
                direction: expected_dir,
                tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
                nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
            }
        );
        assert_eq!(
            candidate.arithmetic_policy,
            SpaceArithmeticPolicy {
                execution_domain: SpaceExecutionDomain::Host,
                term_policy: NumericArithmeticPolicy::Float {
                    width: Some(NumericWidth::F64),
                    policy: None,
                    ranged: false,
                },
                result_policy: expected_result_policy,
            }
        );
        assert_eq!(candidate.term_ty, fixture.float_ty);
        assert_eq!(candidate.result_ty, result_ty);
        assert!(!candidate.has_identity);
    }

    // Verify numeric policy classification across signed, unsigned, unbounded, rational, and policy floats.
    let mut types = TypeTable::new();
    let u16_mod = types.intern(Type::ModularWord(NumericWidth::U16));
    let i32_sat = types.intern(Type::SaturatingWord(NumericWidth::I32));
    let i32_ranged = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, 0, 10);
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let rat_ty = types.intern(Type::Rational);
    let f32_trap = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let f64_ranged = types.ranged_float(FloatPolicy::Saturating, NumericWidth::F64, 0.0, 1.0, true);
    let opt_rat = types.option(rat_ty);
    let space_def = DefId(USER_DEF_ID_BASE + 50);
    let axis_id = DefId(USER_DEF_ID_BASE + 51);
    let axis_int = types.primitive(Primitive::Int);
    let extent_1 = types.intern_index(IndexExpr::Literal(1));
    types.register_space_domain(
        space_def,
        SpaceDomainSpec {
            space_def_id: space_def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: axis_id,
                origin: None,
                name: Symbol(1),
                order: 0,
                ty: axis_int,
                domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(1)]),
                extent: extent_1,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let space_ty = types.space(space_def);
    let poly_builder = FunctionBuilder::new(&types);
    let space_src = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(space_def),
        ty: Some(space_ty),
        span: Span::default(),
    };
    for (term_ty, result_ty, exp_term, exp_res) in [
        (
            u16_mod,
            i32_sat,
            NumericArithmeticPolicy::ExactUnsignedInt {
                width_bits: Some(16),
                policy: Some(IntPolicy::Wrapping),
                ranged: false,
            },
            NumericArithmeticPolicy::ExactSignedInt {
                width_bits: Some(32),
                policy: Some(IntPolicy::Saturating),
                ranged: false,
            },
        ),
        (
            i32_ranged,
            inf_ty,
            NumericArithmeticPolicy::ExactSignedInt {
                width_bits: Some(32),
                policy: Some(IntPolicy::Trapping),
                ranged: true,
            },
            NumericArithmeticPolicy::UnboundedInt,
        ),
        (
            f32_trap,
            f64_ranged,
            NumericArithmeticPolicy::Float {
                width: Some(NumericWidth::F32),
                policy: Some(FloatPolicy::Trapping),
                ranged: false,
            },
            NumericArithmeticPolicy::Float {
                width: Some(NumericWidth::F64),
                policy: Some(FloatPolicy::Saturating),
                ranged: true,
            },
        ),
        (
            rat_ty,
            opt_rat,
            NumericArithmeticPolicy::ExactRational,
            NumericArithmeticPolicy::ExactRational,
        ),
    ] {
        let ret_expr =
            HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(term_ty), span: Span::default() };
        let term_body = HirBlock::simple(
            vec![HirStatement { id: HirId(3), kind: HirStatementKind::Return(Some(ret_expr)), span: Span::default() }],
            None,
            Span::default(),
        );
        let red_expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(result_ty), span: Span::default() };
        let cand = poly_builder
            .discover_space_extremum_candidate(ReductionExpr {
                op: HirReductionOp::Min,
                source: &space_src,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(&term_body),
                identity: None,
                conversion: None,
                expr: &red_expr,
            })
            .unwrap();
        assert_eq!(cand.arithmetic_policy.term_policy, exp_term);
        assert_eq!(cand.arithmetic_policy.result_policy, exp_res);
    }
}

#[test]
fn space_opt_1_1_destructuring_and_field_access_axis_ids_and_binder_rename() {
    let fixture = DialsFixture::new();
    let spec = fixture.types.space_domain(fixture.space_def_id).unwrap();
    let source = fixture.space_source(1);
    let body = fixture.float_return_body(2);
    let expr = fixture.reduction_expr(10, HirReductionOp::Min, fixture.float_ty, false);
    let builder = FunctionBuilder::new(&fixture.types);

    let binding_a = (DefId(100), Symbol(1));
    let binding_b = (DefId(100), Symbol(999));
    let coords_a = [
        (DefId(101), Symbol(2)),
        (DefId(102), Symbol(3)),
        (DefId(103), Symbol(4)),
    ];
    let coords_b = [
        (DefId(101), Symbol(200)),
        (DefId(102), Symbol(300)),
        (DefId(103), Symbol(400)),
    ];

    let cand_a = builder
        .discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &coords_a,
            group: None,
            filum: None,
            binding: Some(&binding_a),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        })
        .unwrap();
    let cand_b = builder
        .discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &coords_b,
            group: None,
            filum: None,
            binding: Some(&binding_b),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        })
        .unwrap();
    assert_eq!(cand_a, cand_b);

    let destruct_point = (DefId(200), Symbol(50));
    let x_def = DefId(201);
    let y_def = DefId(202);
    let z_def = DefId(203);
    let field_expr = |id, point_def, axis_sym| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Field(
            Box::new(HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Path(point_def),
                ty: Some(fixture.point_ty),
                span: Span::default(),
            }),
            axis_sym,
        ),
        ty: Some(fixture.int_ty),
        span: Span::default(),
    };
    let prelude = [
        HirStatement {
            id: HirId(30),
            kind: HirStatementKind::Local(HirLocal {
                def_id: x_def,
                name: Symbol(51),
                ty: Some(fixture.int_ty),
                init: Some(field_expr(31, destruct_point.0, fixture.a_sym)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        },
        HirStatement {
            id: HirId(33),
            kind: HirStatementKind::Local(HirLocal {
                def_id: y_def,
                name: Symbol(52),
                ty: Some(fixture.int_ty),
                init: Some(field_expr(34, destruct_point.0, fixture.b_sym)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        },
        HirStatement {
            id: HirId(36),
            kind: HirStatementKind::Local(HirLocal {
                def_id: z_def,
                name: Symbol(53),
                ty: Some(fixture.int_ty),
                init: Some(field_expr(37, destruct_point.0, fixture.c_sym)),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        },
        HirStatement {
            id: HirId(39),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(40),
                kind: HirExpressionKind::Path(destruct_point.0),
                ty: Some(fixture.point_ty),
                span: Span::default(),
            }),
            span: Span::default(),
        },
    ];
    let expr_destruct = fixture.reduction_expr(90, HirReductionOp::Min, fixture.float_ty, false);
    let cand_destructured = builder
        .discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&destruct_point),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: Some((&prelude, None)),
            expr: &expr_destruct,
        })
        .unwrap();

    assert_eq!(
        cand_destructured.binders.destructured_axes,
        vec![
            SpaceAxisBinding { local_def_id: x_def, axis_index: 0, axis_def_id: fixture.a_id },
            SpaceAxisBinding { local_def_id: y_def, axis_index: 1, axis_def_id: fixture.b_id },
            SpaceAxisBinding { local_def_id: z_def, axis_index: 2, axis_def_id: fixture.c_id },
        ]
    );
    assert_eq!(
        cand_a
            .binders
            .resolve_axis_ref(&field_expr(50, binding_a.0, fixture.a_sym), spec),
        Some((0, fixture.a_id))
    );
    assert_eq!(
        cand_a
            .binders
            .resolve_axis_ref(&field_expr(52, binding_a.0, fixture.b_sym), spec),
        Some((1, fixture.b_id))
    );
    assert_eq!(
        cand_a
            .binders
            .resolve_axis_ref(&field_expr(54, binding_a.0, fixture.c_sym), spec),
        Some((2, fixture.c_id))
    );
    let path_expr = |id, def_id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(fixture.int_ty),
        span: Span::default(),
    };
    assert_eq!(
        cand_destructured
            .binders
            .resolve_axis_ref(&path_expr(60, x_def), spec),
        Some((0, fixture.a_id))
    );
    assert_eq!(
        cand_destructured
            .binders
            .resolve_axis_ref(&path_expr(61, y_def), spec),
        Some((1, fixture.b_id))
    );
    assert_eq!(
        cand_destructured
            .binders
            .resolve_axis_ref(&path_expr(62, z_def), spec),
        Some((2, fixture.c_id))
    );
    assert_eq!(cand_a.plan_shape(), cand_destructured.plan_shape());

    // Unsupported binder conversion (raw_binding present or arbitrary statement) declines cleanly.
    let raw_binding = (DefId(299), Symbol(99));
    let declined_raw = builder.discover_space_extremum_candidate(ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&destruct_point),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: Some((&prelude, Some(&raw_binding))),
        expr: &expr_destruct,
    });
    assert_eq!(declined_raw, Err(SpaceExtremumDecline::UnsupportedBinderConversion));
}

#[test]
fn space_opt_1_1_declines_grouped_tensor_sum_first_carried_and_effectful() {
    let mut fixture = DialsFixture::new();
    let dim = fixture.types.intern_index(IndexExpr::Literal(4));
    let shape = fixture.types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = fixture.types.tensor_with_shape(fixture.float_ty, shape);
    let mapping_def = DefId(USER_DEF_ID_BASE + 80);
    let mapping_ty = fixture.types.space(mapping_def);
    fixture.types.register_space_mapping(
        mapping_def,
        SpaceMappingSpec {
            type_param_names: Vec::new(),
            domain: SpaceRef::Named(fixture.space_def_id),
            codomain: SpaceRef::Named(fixture.space_def_id),
            alias: None,
        },
    );

    let builder = FunctionBuilder::new(&fixture.types);
    let space_source = fixture.space_source(1);
    let body = fixture.float_return_body(2);
    let binding = (DefId(100), Symbol(1));
    let group_expr = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Path(DefId(101)),
        ty: Some(fixture.int_ty),
        span: Span::default(),
    };
    let expr = fixture.reduction_expr(30, HirReductionOp::Min, fixture.float_ty, false);

    // Grouped space fold -> GroupedReduction.
    assert_eq!(
        builder.discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &space_source,
            lockstep: &[],
            coordinates: &[],
            group: Some(&group_expr),
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        }),
        Err(SpaceExtremumDecline::GroupedReduction)
    );

    // Tensor argmin -> NotSpaceSource.
    let tensor_source = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Path(DefId(41)),
        ty: Some(tensor_ty),
        span: Span::default(),
    };
    assert_eq!(
        builder.discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &tensor_source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        }),
        Err(SpaceExtremumDecline::NotSpaceSource)
    );

    // Mapping space -> MappingSpace.
    let mapping_source = HirExpression {
        id: HirId(42),
        kind: HirExpressionKind::Path(mapping_def),
        ty: Some(mapping_ty),
        span: Span::default(),
    };
    assert_eq!(
        builder.discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &mapping_source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        }),
        Err(SpaceExtremumDecline::MappingSpace)
    );

    // Space Sum and First -> UnsupportedOperator.
    for op in [HirReductionOp::Sum, HirReductionOp::First] {
        assert_eq!(
            builder.discover_space_extremum_candidate(ReductionExpr {
                op,
                source: &space_source,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(&body),
                identity: None,
                conversion: None,
                expr: &expr,
            }),
            Err(SpaceExtremumDecline::UnsupportedOperator(op))
        );
    }

    // Thread directive -> ThreadDirective.
    assert_eq!(
        builder.discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &space_source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: Some(HirFilumDirective::Lane),
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &expr,
        }),
        Err(SpaceExtremumDecline::ThreadDirective)
    );

    // Carried reduction -> CarriedReduction.
    assert_eq!(classify_carried_reduction(), SpaceExtremumDecline::CarriedReduction);
    assert_eq!(
        discover_space_extremum_candidate_for_carried(Span::default()),
        Err(SpaceExtremumDecline::CarriedReduction)
    );

    // Mutable binder -> MutableBinder.
    let mutable_expr = fixture.reduction_expr(50, HirReductionOp::Min, fixture.float_ty, true);
    assert_eq!(
        builder.discover_space_extremum_candidate(ReductionExpr {
            op: HirReductionOp::Min,
            source: &space_source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &mutable_expr,
        }),
        Err(SpaceExtremumDecline::MutableBinder)
    );

    // Effectful bodies: outer assignment, throw, top-level break.
    let outer_assign_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(60),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(61),
                    kind: HirExpressionKind::Assign(
                        Box::new(HirExpression {
                            id: HirId(62),
                            kind: HirExpressionKind::Path(DefId(777)),
                            ty: Some(fixture.float_ty),
                            span: Span::default(),
                        }),
                        Box::new(HirExpression {
                            id: HirId(63),
                            kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
                            ty: Some(fixture.float_ty),
                            span: Span::default(),
                        }),
                    ),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(64),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(65),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(1.0)),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    let throw_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(70),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(71),
                    kind: HirExpressionKind::Throw(Box::new(HirExpression {
                        id: HirId(72),
                        kind: HirExpressionKind::Empty,
                        ty: Some(fixture.int_ty),
                        span: Span::default(),
                    })),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(73),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(74),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(1.0)),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    let break_body = HirBlock::simple(
        vec![
            HirStatement { id: HirId(80), kind: HirStatementKind::Break(None), span: Span::default() },
            HirStatement {
                id: HirId(81),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(82),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(1.0)),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    for bad_body in [&outer_assign_body, &throw_body, &break_body] {
        assert_eq!(
            builder.discover_space_extremum_candidate(ReductionExpr {
                op: HirReductionOp::Min,
                source: &space_source,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(bad_body),
                identity: None,
                conversion: None,
                expr: &expr,
            }),
            Err(SpaceExtremumDecline::EffectfulBody)
        );
    }

    // Pure local binding mutation + ordinary function call inside body remain admitted.
    let local_id = DefId(888);
    let admitted_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(90),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: local_id,
                    name: Symbol(88),
                    ty: Some(fixture.float_ty),
                    init: Some(HirExpression {
                        id: HirId(91),
                        kind: HirExpressionKind::Call(
                            Box::new(HirExpression {
                                id: HirId(92),
                                kind: HirExpressionKind::Path(DefId(889)),
                                ty: None,
                                span: Span::default(),
                            }),
                            Vec::new(),
                            Vec::new(),
                            None,
                        ),
                        ty: Some(fixture.float_ty),
                        span: Span::default(),
                    }),
                    mutable: true,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(93),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(94),
                    kind: HirExpressionKind::Assign(
                        Box::new(HirExpression {
                            id: HirId(95),
                            kind: HirExpressionKind::Path(local_id),
                            ty: Some(fixture.float_ty),
                            span: Span::default(),
                        }),
                        Box::new(HirExpression {
                            id: HirId(96),
                            kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
                            ty: Some(fixture.float_ty),
                            span: Span::default(),
                        }),
                    ),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(97),
                kind: HirStatementKind::Return(Some(HirExpression {
                    id: HirId(98),
                    kind: HirExpressionKind::Path(local_id),
                    ty: Some(fixture.float_ty),
                    span: Span::default(),
                })),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    assert!(
        builder
            .discover_space_extremum_candidate(ReductionExpr {
                op: HirReductionOp::Min,
                source: &space_source,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(&admitted_body),
                identity: None,
                conversion: None,
                expr: &expr,
            })
            .is_ok()
    );
    assert!(builder.errors.is_empty());
}

#[test]
fn space_opt_1_1_discovery_preserves_ordinary_mir_and_state() {
    let fixture = DialsFixture::new();
    let source = fixture.space_source(1);
    let body = fixture.float_return_body(2);
    let binding = (DefId(100), Symbol(1));

    for op in [HirReductionOp::Min, HirReductionOp::Sum] {
        let expr = fixture.reduction_expr(10, op, fixture.float_ty, false);
        let reduction = ReductionExpr {
            op,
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
            expr: &expr,
        };

        let mut builder_with_hook = FunctionBuilder::new(&fixture.types);
        let entry_a = builder_with_hook.fresh_block(Span::default());
        builder_with_hook.switch_to(entry_a);
        let blocks_before: Vec<_> = builder_with_hook
            .blocks
            .iter()
            .map(|b| (b.id, b.statements.clone(), b.terminator.clone(), b.span))
            .collect();
        let temps_before = builder_with_hook.temps.clone();
        let locals_before = builder_with_hook.storage.locals.clone();
        let bindings_before: Vec<_> = builder_with_hook
            .bindings
            .iter()
            .map(|(k, v)| (*k, v.local, v.ty))
            .collect();

        let discovery = builder_with_hook.discover_space_extremum_candidate(reduction);
        assert_eq!(discovery.is_ok(), op == HirReductionOp::Min);
        assert!(builder_with_hook.errors.is_empty());
        let blocks_after_probe: Vec<_> = builder_with_hook
            .blocks
            .iter()
            .map(|b| (b.id, b.statements.clone(), b.terminator.clone(), b.span))
            .collect();
        assert_eq!(blocks_after_probe, blocks_before);
        assert_eq!(builder_with_hook.temps, temps_before);
        assert_eq!(builder_with_hook.storage.locals, locals_before);
        let bindings_after_probe: Vec<_> = builder_with_hook
            .bindings
            .iter()
            .map(|(k, v)| (*k, v.local, v.ty))
            .collect();
        assert_eq!(bindings_after_probe, bindings_before);

        let mut builder_direct = FunctionBuilder::new(&fixture.types);
        let entry_b = builder_direct.fresh_block(Span::default());
        builder_direct.switch_to(entry_b);

        let result_with_hook = builder_with_hook.lower_reduction_expr(reduction);
        let result_direct = builder_direct.lower_space_reduction(reduction);
        assert!(result_with_hook.is_some());
        assert_eq!(result_with_hook, result_direct);
        assert!(builder_with_hook.errors.is_empty());
        assert_eq!(builder_with_hook.errors, builder_direct.errors);
        assert_eq!(builder_with_hook.temps, builder_direct.temps);
        assert_eq!(builder_with_hook.storage.locals, builder_direct.storage.locals);
        let hook_blocks: Vec<_> = builder_with_hook
            .blocks
            .iter()
            .map(|b| (b.id, &b.statements, &b.terminator, b.span))
            .collect();
        let direct_blocks: Vec<_> = builder_direct
            .blocks
            .iter()
            .map(|b| (b.id, &b.statements, &b.terminator, b.span))
            .collect();
        assert_eq!(hook_blocks, direct_blocks);
    }
}
