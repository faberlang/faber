//! Eligibility-analysis unit tests for scalar replacement of nonescaping `Point` aggregates.

use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirClosureEnvironmentId, MirClosureValue, MirConstant, MirFunction,
    MirFunctionId, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceDomainSpec, SpacePredicateExpr, SpaceRef, Type, TypeTable,
};

use super::point_scalar::{PointRejectReason, PointScalarPlan, analyze_construct};

struct Fixture {
    types: TypeTable,
    interner: Interner,
    int_ty: MirType,
    wide_ty: MirType,
    bool_ty: MirType,
    point_ty: MirType,
    wide_point_ty: MirType,
    space_def: DefId,
    axis_x: Symbol,
    axis_y: Symbol,
    axis_unknown: Symbol,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let int_ty_id = types.intern(Type::Primitive(Primitive::Int));
        let int_ty = MirType::semantic(int_ty_id);
        let wide_ty_id = types.intern(Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::SignedBits(65),
        ));
        let wide_ty = MirType::semantic(wide_ty_id);
        let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

        let axis_x = interner.intern("x");
        let axis_y = interner.intern("y");
        let axis_unknown = interner.intern("z");
        let extent = types.intern_index(IndexExpr::Literal(3));

        let space_def = DefId(5000);
        types.register_space_domain(
            space_def,
            SpaceDomainSpec {
                space_def_id: space_def,
                type_param_names: Vec::new(),
                axes: vec![
                    SpaceAxisSpec {
                        def_id: DefId(5001),
                        origin: None,
                        name: axis_x,
                        order: 0,
                        ty: int_ty_id,
                        domain: SpaceAxisDomain::IntRange {
                            start: SpaceAxisValue::Int(0),
                            end: SpaceAxisValue::Int(3),
                            inclusive: false,
                            step: 1,
                        },
                        extent,
                        requires_runtime_uniqueness_check: false,
                    },
                    SpaceAxisSpec {
                        def_id: DefId(5002),
                        origin: None,
                        name: axis_y,
                        order: 1,
                        ty: int_ty_id,
                        domain: SpaceAxisDomain::IntRange {
                            start: SpaceAxisValue::Int(0),
                            end: SpaceAxisValue::Int(3),
                            inclusive: false,
                            step: 1,
                        },
                        extent,
                        requires_runtime_uniqueness_check: false,
                    },
                ],
                methods: Vec::new(),
                predicate: SpacePredicateExpr::bool(true),
            },
        );
        let point_ty = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(space_def))));

        let wide_space_def = DefId(5010);
        types.register_space_domain(
            wide_space_def,
            SpaceDomainSpec {
                space_def_id: wide_space_def,
                type_param_names: Vec::new(),
                axes: vec![SpaceAxisSpec {
                    def_id: DefId(5011),
                    origin: None,
                    name: axis_x,
                    order: 0,
                    ty: wide_ty_id,
                    domain: SpaceAxisDomain::IntRange {
                        start: SpaceAxisValue::Int(0),
                        end: SpaceAxisValue::Int(3),
                        inclusive: false,
                        step: 1,
                    },
                    extent,
                    requires_runtime_uniqueness_check: false,
                }],
                methods: Vec::new(),
                predicate: SpacePredicateExpr::bool(true),
            },
        );
        let wide_point_ty =
            MirType::semantic(types.intern(Type::Point(SpaceRef::Named(wide_space_def))));

        Self {
            types,
            interner,
            int_ty,
            wide_ty,
            bool_ty,
            point_ty,
            wide_point_ty,
            space_def,
            axis_x,
            axis_y,
            axis_unknown,
        }
    }

    fn local(&self, id: u32, ty: MirType) -> MirLocal {
        MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: true,
            span: Span::default(),
        }
    }

    fn temp(&self, id: u32, ty: MirType) -> MirTemp {
        MirTemp {
            id: MirTempId(id),
            ty,
            span: Span::default(),
        }
    }

    fn field(&self, local: u32, name: Symbol) -> MirOperand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(local)),
            projections: vec![MirProjection::Field(name)],
        })
    }

    fn construct_point(
        &self,
        dest: MirPlace,
        ty: MirType,
        items: Vec<MirAggregateItem>,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: dest,
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Point,
                    ty,
                    fields: MirAggregateFields::Ordered(items),
                },
            },
            span: Span::default(),
        }
    }

    fn assign_op(&self, val_id: u32, place: MirPlace, ty: MirType, op: MirOperand) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(val_id),
                    kind: MirValueKind::Operand(op),
                    ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn assign_add(
        &self,
        val_id: u32,
        place: MirPlace,
        lhs: MirOperand,
        rhs: MirOperand,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(val_id),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs,
                        rhs,
                    },
                    ty: self.int_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    /// Standard space-loop shape:
    /// entry(0) -> cond(1) -> decode(2: x=..., y=..., t0=Point(x,y), p=t0) -> body(3: sum+=p.x+p.y) -> inc(4) -> cond(1)
    /// cond(1) -> after(5: return sum)
    fn binder_loop_function(&self) -> MirFunction {
        let _ = (self.space_def, &self.interner);
        MirFunction {
            id: MirFunctionId(0),
            name: None,
            source: None,
            params: Vec::new(),
            locals: vec![
                self.local(0, self.int_ty),
                self.local(1, self.int_ty),
                self.local(2, self.int_ty),
                self.local(3, self.int_ty),
                self.local(4, self.point_ty),
            ],
            temps: vec![
                self.temp(0, self.point_ty),
                self.temp(1, self.bool_ty),
                self.temp(2, self.int_ty),
            ],
            return_ty: self.int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        self.assign_op(
                            0,
                            MirPlace::local(MirLocalId(0)),
                            self.int_ty,
                            MirOperand::Constant(MirConstant::Int(0)),
                        ),
                        self.assign_op(
                            1,
                            MirPlace::local(MirLocalId(1)),
                            self.int_ty,
                            MirOperand::Constant(MirConstant::Int(0)),
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Lt,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                                },
                                ty: self.bool_ty,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(1)),
                            then_block: MirBlockId(2),
                            else_block: MirBlockId(5),
                        },
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![
                        self.assign_op(
                            3,
                            MirPlace::local(MirLocalId(2)),
                            self.int_ty,
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ),
                        self.assign_op(
                            4,
                            MirPlace::local(MirLocalId(3)),
                            self.int_ty,
                            MirOperand::Constant(MirConstant::Int(2)),
                        ),
                        self.construct_point(
                            MirPlace::temp(MirTempId(0)),
                            self.point_ty,
                            vec![
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(2),
                                ))),
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(3),
                                ))),
                            ],
                        ),
                        self.assign_op(
                            5,
                            MirPlace::local(MirLocalId(4)),
                            self.point_ty,
                            MirOperand::Temp(MirTempId(0)),
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(3)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: vec![
                        self.assign_add(
                            6,
                            MirPlace::temp(MirTempId(2)),
                            self.field(4, self.axis_x),
                            self.field(4, self.axis_y),
                        ),
                        self.assign_add(
                            7,
                            MirPlace::local(MirLocalId(1)),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Temp(MirTempId(2)),
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(4)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(4),
                    statements: vec![self.assign_add(
                        8,
                        MirPlace::local(MirLocalId(0)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(1)),
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(5),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            span: Span::default(),
        }
    }
}

#[test]
fn accepts_binder_shaped_loop_and_records_move() {
    let f = Fixture::new();
    let func = f.binder_loop_function();
    let point = analyze_construct(&func, &f.types, 2, 2).expect("eligible binder loop");
    assert_eq!(point.construct_block, MirBlockId(2));
    assert_eq!(point.construct_stmt_idx, 2);
    assert_eq!(point.move_stmt, Some(3));
    assert_eq!(point.axes.len(), 2);

    let plan = PointScalarPlan::for_function(&func, &f.types);
    assert!(plan.construct_at(MirBlockId(2), 2).is_some());
    assert!(plan.is_move_stmt(MirBlockId(2), 3));
}

#[test]
fn accepts_dominated_branch_reads() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].terminator.kind = MirTerminatorKind::Branch {
        condition: MirOperand::Constant(MirConstant::Bool(true)),
        then_block: MirBlockId(4),
        else_block: MirBlockId(6),
    };
    func.blocks.push(MirBlock {
        id: MirBlockId(6),
        statements: vec![f.assign_add(
            20,
            MirPlace::local(MirLocalId(1)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            f.field(4, f.axis_x),
        )],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Goto(MirBlockId(4)),
            span: Span::default(),
        },
        span: Span::default(),
    });
    assert!(analyze_construct(&func, &f.types, 2, 2).is_ok());
}

#[test]
fn rejects_whole_return() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.return_ty = f.point_ty;
    func.blocks[3].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::WholePlaceUse
    );
}

#[test]
fn rejects_whole_call_arg() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(9)),
            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
        },
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::WholePlaceUse
    );
}

#[test]
fn rejects_alias_copy() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.locals.push(f.local(5, f.point_ty));
    func.blocks[3].statements.push(f.assign_op(
        30,
        MirPlace::local(MirLocalId(5)),
        f.point_ty,
        MirOperand::Place(MirPlace::local(MirLocalId(4))),
    ));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::WholePlaceUse
    );
}

#[test]
fn rejects_closure_capture() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(31),
                kind: MirValueKind::Closure(MirClosureValue {
                    function: MirFunctionId(1),
                    environment: f.field(4, f.axis_x),
                    environment_id: MirClosureEnvironmentId(0),
                }),
                ty: f.int_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::ClosureCapture
    );
}

#[test]
fn rejects_field_mutation() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(f.assign_op(
        32,
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(4)),
            projections: vec![MirProjection::Field(f.axis_x)],
        },
        f.int_ty,
        MirOperand::Constant(MirConstant::Int(9)),
    ));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::Mutation
    );
}

#[test]
fn rejects_second_carrier_write() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(f.construct_point(
        MirPlace::local(MirLocalId(4)),
        f.point_ty,
        vec![
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
        ],
    ));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::ReassignedOrParameterSlot
    );
}

#[test]
fn rejects_param_carrier() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.locals.retain(|l| l.id != MirLocalId(4));
    func.params.push(MirParam {
        local: MirLocalId(4),
        name: None,
        ty: f.point_ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::ReassignedOrParameterSlot
    );
}

#[test]
fn rejects_read_in_after_block() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[5].terminator.kind = MirTerminatorKind::Return(Some(f.field(4, f.axis_x)));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::NonDominatedRead
    );
}

#[test]
fn rejects_read_before_move_in_same_block() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[2].statements.insert(
        3,
        f.assign_add(
            40,
            MirPlace::local(MirLocalId(1)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            f.field(4, f.axis_x),
        ),
    );
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::NonDominatedRead
    );
}

#[test]
fn rejects_chained_projection_and_unknown_axis() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(f.assign_op(
        41,
        MirPlace::local(MirLocalId(1)),
        f.int_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(4)),
            projections: vec![
                MirProjection::Field(f.axis_x),
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
            ],
        }),
    ));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::ChainedProjection
    );

    let mut func2 = f.binder_loop_function();
    func2.blocks[3].statements.push(f.assign_op(
        42,
        MirPlace::local(MirLocalId(1)),
        f.int_ty,
        f.field(4, f.axis_unknown),
    ));
    assert_eq!(
        analyze_construct(&func2, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::UnknownAxis
    );
}

#[test]
fn rejects_wide_axis_and_spread_item() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.locals.retain(|l| l.id != MirLocalId(4));
    func.temps.retain(|t| t.id != MirTempId(0));
    func.locals.push(f.local(4, f.wide_point_ty));
    func.temps.push(f.temp(0, f.wide_point_ty));
    func.blocks[2].statements[2] = f.construct_point(
        MirPlace::temp(MirTempId(0)),
        f.wide_point_ty,
        vec![MirAggregateItem::Operand(MirOperand::Place(
            MirPlace::local(MirLocalId(2)),
        ))],
    );
    func.blocks[2].statements[3] = f.assign_op(
        5,
        MirPlace::local(MirLocalId(4)),
        f.wide_point_ty,
        MirOperand::Temp(MirTempId(0)),
    );
    let _ = f.wide_ty;
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::WideAxis
    );

    let mut func2 = f.binder_loop_function();
    func2.blocks[2].statements[2] = f.construct_point(
        MirPlace::temp(MirTempId(0)),
        f.point_ty,
        vec![
            MirAggregateItem::Spread(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        ],
    );
    assert_eq!(
        analyze_construct(&func2, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::SpreadItem
    );
}

#[test]
fn rejects_async_generator_and_failable_functions() {
    let f = Fixture::new();
    let mut async_fn = f.binder_loop_function();
    async_fn.is_async = true;
    assert_eq!(
        analyze_construct(&async_fn, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::AsyncOrGeneratorFunction
    );

    let mut gen_fn = f.binder_loop_function();
    gen_fn.is_generator = true;
    assert_eq!(
        analyze_construct(&gen_fn, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::AsyncOrGeneratorFunction
    );

    let mut err_fn = f.binder_loop_function();
    err_fn.error_ty = Some(f.int_ty);
    assert_eq!(
        analyze_construct(&err_fn, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::FailableFunction
    );
}

#[test]
fn rejects_self_referential_construct() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[2].statements[2] = f.construct_point(
        MirPlace::temp(MirTempId(0)),
        f.point_ty,
        vec![
            MirAggregateItem::Operand(f.field(4, f.axis_x)),
            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        ],
    );
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::SelfReferentialConstruct
    );
}

#[test]
fn rejects_used_move_value_id() {
    let f = Fixture::new();
    let mut func = f.binder_loop_function();
    func.blocks[3].statements.push(f.assign_op(
        50,
        MirPlace::local(MirLocalId(1)),
        f.int_ty,
        MirOperand::Value(MirValueId(5)),
    ));
    assert_eq!(
        analyze_construct(&func, &f.types, 2, 2).unwrap_err(),
        PointRejectReason::MoveValueUsed
    );
}
