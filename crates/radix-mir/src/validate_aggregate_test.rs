use super::*;

// -----------------------------------------------------------------------
// validation step 1B — tuple aggregate construction
// -----------------------------------------------------------------------

#[test]
fn tuple_aggregate_valid() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens, bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: tuple_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_mty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                    true,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                    false,
                                ))),
                            ]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: tuple_mty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn return_accepts_runtime_dependent_tensor_shape_relation() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarExpression {
        expression: 7,
    }));
    let from = MirType::semantic(types.tensor_with_shape(element, runtime));
    let literal = types.intern_index(IndexExpr::Literal(3));
    let to = MirType::semantic(types.tensor_with_shape(element, literal));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: from,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: to,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        !errors
            .iter()
            .any(|error| error.contains("return type mismatch")),
        "unexpected return mismatch: {errors:?}"
    );
}

#[test]
fn tuple_aggregate_element_count_mismatch() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    // Tuple arity 2 but we provide 1 element
    let tuple_tid = types.tuple(vec![bivalens, bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: tuple_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_mty,
                            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                                MirOperand::Constant(MirConstant::Bool(true)),
                            )]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: tuple_mty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("element count")),
        "expected 'element count' error, got: {errors:?}"
    );
}

#[test]
fn tuple_aggregate_element_type_mismatch() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens, bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: tuple_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_mty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                    true,
                                ))),
                                // Second element should be bivalens but is integer
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    42,
                                ))),
                            ]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: tuple_mty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("element type mismatch")),
        "expected 'element type mismatch' error, got: {errors:?}"
    );
}

#[test]
fn tuple_aggregate_spread_rejected() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens, bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_mty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(
                                    true,
                                ))),
                                MirAggregateItem::Spread(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                })),
                            ]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: tuple_mty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("tuple aggregate spread is unsupported")),
        "expected 'tuple aggregate spread is unsupported' error, got: {errors:?}"
    );
}

/// Program constructing an aggregate with an ordinary element and a spread source.
fn collection_spread_program(
    kind: MirAggregateKind,
    aggregate_ty: TypeId,
    source_ty: TypeId,
) -> MirProgram {
    let aggregate_mty = MirType::semantic(aggregate_ty);
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: aggregate_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: MirType::semantic(source_ty),
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind,
                            ty: aggregate_mty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    0,
                                ))),
                                MirAggregateItem::Spread(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                })),
                            ]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![],
                    }))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: aggregate_mty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn array_spread_program(array_ty: TypeId, source_ty: TypeId) -> MirProgram {
    collection_spread_program(MirAggregateKind::Array, array_ty, source_ty)
}

#[test]
fn array_aggregate_accepts_spread_of_bounded_array() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let array_tid = types.array(number);
    let cap = types.intern_index(IndexExpr::Literal(2));
    let bounded_tid = types.bounded_array(number, cap);

    let program = array_spread_program(array_tid, bounded_tid);
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn set_aggregate_spread_is_rejected_by_validation() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let set_ty = types.set(number);

    let program = collection_spread_program(MirAggregateKind::Set, set_ty, set_ty);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("set aggregate spread is unsupported")),
        "expected set spread to be rejected, got: {errors:?}"
    );
}

#[test]
fn array_aggregate_rejects_spread_of_mismatched_element() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let bivalens = types.primitive(Primitive::Bool);
    let array_tid = types.array(number);
    let cap = types.intern_index(IndexExpr::Literal(2));
    let bounded_tid = types.bounded_array(bivalens, cap);

    let program = array_spread_program(array_tid, bounded_tid);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("aggregate spread type mismatch")),
        "expected 'aggregate spread type mismatch' error, got: {errors:?}"
    );
}

#[test]
fn tuple_aggregate_empty() {
    let mut types = TypeTable::new();
    // Empty tuple () is the unit type.
    let unit_tid = types.unit();
    let unit_mty = MirType::semantic(unit_tid);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: unit_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: unit_mty,
                            fields: MirAggregateFields::Ordered(vec![]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected no errors for empty tuple, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// validation step 1B — tuple index projection
// -----------------------------------------------------------------------

#[test]
fn tuple_index_projection_valid() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);
    let bivalens_mty = MirType::semantic(bivalens);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Index(MirOperand::Constant(
                                    MirConstant::Int(0),
                                ))],
                            })),
                            ty: bivalens_mty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn tuple_index_projection_out_of_bounds() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);
    let bivalens_mty = MirType::semantic(bivalens);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Index(MirOperand::Constant(
                                    MirConstant::Int(5),
                                ))],
                            })),
                            // The out-of-bounds index means project_index returns None,
                            // so the value ty won't be checked against the projection result.
                            // Use a placeholder type since the value is never fully resolved.
                            ty: bivalens_mty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("out of bounds")),
        "expected 'out of bounds' error, got: {errors:?}"
    );
}

#[test]
fn tuple_index_projection_non_constant() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let number = types.primitive(Primitive::Int);
    let tuple_tid = types.tuple(vec![bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);
    let number_mty = MirType::semantic(number);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Index(
                                    // Non-constant index: a place operand
                                    MirOperand::Place(MirPlace {
                                        base: MirPlaceBase::Local(MirLocalId(1)),
                                        projections: vec![],
                                    }),
                                )],
                            })),
                            ty: number_mty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("compile-time constant index")),
        "expected 'compile-time constant index' error, got: {errors:?}"
    );
}

#[test]
fn tuple_index_projection_rejects_negative_index() {
    let mut types = TypeTable::new();
    let bivalens = types.primitive(Primitive::Bool);
    let tuple_tid = types.tuple(vec![bivalens]);
    let tuple_mty = MirType::semantic(tuple_tid);
    let bivalens_mty = MirType::semantic(bivalens);

    // Negative index -1 on 1-element tuple must be rejected.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: tuple_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Index(MirOperand::Constant(
                                    MirConstant::Int(-1),
                                ))],
                            })),
                            ty: bivalens_mty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("out of bounds")),
        "expected 'out of bounds' error for negative index, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// Named aggregate fitting-int (Family B / triga Material.side)
// -----------------------------------------------------------------------

/// Struct `{ int<u32> side }` constructed with a single named field.
fn named_int_u32_field_program(
    types: &mut TypeTable,
    field_value: MirOperand,
) -> (MirProgram, DefId, Symbol) {
    let def_id = DefId(1);
    let field = Symbol(0);
    let _int_u32 = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(def_id)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: struct_ty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Struct(def_id),
                            ty: struct_ty,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: field,
                                value: field_value,
                            }]),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    (program, def_id, field)
}

fn named_int_u32_context(
    types: &TypeTable,
    def_id: DefId,
    field: Symbol,
) -> MirValidationContext<'_> {
    let int_u32 = types
        .find_sized_numeric(Primitive::Int, NumericWidth::U32)
        .expect("u32 interned");
    let mut context = MirValidationContext::new(types);
    let mut fields = FxHashMap::default();
    fields.insert(field, MirType::semantic(int_u32));
    context.struct_fields.insert(def_id, fields);
    context
}

#[test]
fn named_aggregate_accepts_fitting_int_literal() {
    // HIR already accepts `Material { side = 0 }` for `int<u32> side`.
    // MIR constants carry plain `numerus`; collections honor the fitting-int
    // exception, named aggregates must too.
    let mut types = TypeTable::new();
    let (program, def_id, field) =
        named_int_u32_field_program(&mut types, MirOperand::Constant(MirConstant::Int(0)));
    let context = named_int_u32_context(&types, def_id, field);
    let errors = validate_with(&program, &context);
    assert!(
        errors.is_empty(),
        "expected fitting signatus literal into u32 named field, got: {errors:?}"
    );
}

#[test]
fn named_aggregate_rejects_out_of_range_int_literal() {
    let mut types = TypeTable::new();
    let (program, def_id, field) = named_int_u32_field_program(
        &mut types,
        MirOperand::Constant(MirConstant::Int(i64::from(u32::MAX) + 1)),
    );
    let context = named_int_u32_context(&types, def_id, field);
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("named aggregate field type mismatch")),
        "expected out-of-range literal still rejected, got: {errors:?}"
    );
}

#[test]
fn named_aggregate_rejects_non_integer_field_mismatch() {
    let mut types = TypeTable::new();
    let (program, def_id, field) =
        named_int_u32_field_program(&mut types, MirOperand::Constant(MirConstant::Bool(false)));
    let context = named_int_u32_context(&types, def_id, field);
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("named aggregate field type mismatch")),
        "expected bool into u32 field still rejected, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// MLC-1: bytes<N> carrier validation row
// -----------------------------------------------------------------------

/// Minimal valid program with one local of `octeti<N>` — the bounded byte
/// carrier is a validation leaf and must validate cleanly.
#[test]
fn bounded_bytes_local_validates_as_leaf_carrier() {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(IndexExpr::Literal(8));
    let octeti8 = MirType::semantic(types.intern(Type::BoundedBytes { capacity }));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: octeti8,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

// -----------------------------------------------------------------------
// Interval aggregate window step
// -----------------------------------------------------------------------

/// One function constructing an interval of `interval_ty` from `items`.
fn interval_program_with_ty(
    types: &mut TypeTable,
    interval_ty: MirType,
    items: Vec<MirAggregateItem>,
) -> MirProgram {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: interval_ty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Interval { inclusive: false },
                            ty: interval_ty,
                            fields: MirAggregateFields::Ordered(items),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// One function constructing `intervallum<numerus>` from `items`.
fn interval_program(types: &mut TypeTable, items: Vec<MirAggregateItem>) -> MirProgram {
    let number = types.primitive(Primitive::Int);
    let interval_ty = MirType::semantic(types.intervallum(number));
    interval_program_with_ty(types, interval_ty, items)
}

fn interval_items(step: Option<MirAggregateItem>) -> Vec<MirAggregateItem> {
    let mut items = vec![
        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(6))),
    ];
    items.extend(step);
    items
}

#[test]
fn interval_aggregate_accepts_numeric_step() {
    let mut types = TypeTable::new();
    let step = MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2)));
    let program = interval_program(&mut types, interval_items(Some(step)));
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn interval_aggregate_rejects_undefined_step_operand() {
    let mut types = TypeTable::new();
    let step = MirAggregateItem::Operand(MirOperand::Value(MirValueId(9)));
    let program = interval_program(&mut types, interval_items(Some(step)));
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("value v9 is not defined")),
        "expected the step operand to be validated, got: {errors:?}"
    );
}

#[test]
fn interval_aggregate_rejects_non_numeric_step() {
    let mut types = TypeTable::new();
    let step = MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(true)));
    let program = interval_program(&mut types, interval_items(Some(step)));
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("interval aggregate step must be numeric")),
        "expected non-numeric step rejected, got: {errors:?}"
    );
}

#[test]
fn interval_aggregate_accepts_stepped_type_and_third_field() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let step_index = types.intern_index(IndexExpr::Literal(2));
    let interval_ty = MirType::semantic(types.intervallum_with_step(number, step_index));
    let step = MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2)));
    let program = interval_program_with_ty(&mut types, interval_ty, interval_items(Some(step)));
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn interval_aggregate_rejects_spread_step() {
    let mut types = TypeTable::new();
    let step = MirAggregateItem::Spread(MirOperand::Constant(MirConstant::Int(2)));
    let program = interval_program(&mut types, interval_items(Some(step)));
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("interval aggregate step cannot spread")),
        "expected spread step rejected, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// Enum variant positional payload aggregate
// -----------------------------------------------------------------------

/// One function constructing variant `variant` of `enum_def` from positional
/// `items`.
fn ordered_variant_program(
    types: &mut TypeTable,
    enum_def: DefId,
    variant: DefId,
    items: Vec<MirAggregateItem>,
) -> MirProgram {
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: enum_ty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        },
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(variant),
                            ty: enum_ty,
                            fields: MirAggregateFields::Ordered(items),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Validation context registering `variant` under `enum_def` with payload
/// fields in declaration order.
fn ordered_variant_context(
    types: &TypeTable,
    enum_def: DefId,
    variant: DefId,
    fields: Vec<(Symbol, MirType)>,
) -> MirValidationContext<'_> {
    let mut context = MirValidationContext::new(types);
    context.variant_parents.insert(variant, enum_def);
    context.enum_variants.insert(enum_def, vec![variant]);
    let mut field_map = FxHashMap::default();
    let mut order = Vec::new();
    for (name, ty) in fields {
        field_map.insert(name, ty);
        order.push(name);
    }
    context.variant_fields.insert(variant, field_map);
    context.variant_field_order.insert(variant, order);
    context
}

fn number_and_bivalens(types: &mut TypeTable) -> (MirType, MirType) {
    (
        MirType::semantic(types.primitive(Primitive::Int)),
        MirType::semantic(types.primitive(Primitive::Bool)),
    )
}

#[test]
fn ordered_variant_aggregate_accepts_declared_payload() {
    let mut types = TypeTable::new();
    let (number, bivalens) = number_and_bivalens(&mut types);
    let enum_def = DefId(1);
    let variant = DefId(2);
    let program = ordered_variant_program(
        &mut types,
        enum_def,
        variant,
        vec![
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(7))),
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(true))),
        ],
    );
    let context = ordered_variant_context(
        &types,
        enum_def,
        variant,
        vec![(Symbol(0), number), (Symbol(1), bivalens)],
    );
    let errors = validate_with(&program, &context);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn ordered_variant_aggregate_rejects_missing_payload_operand() {
    let mut types = TypeTable::new();
    let (number, bivalens) = number_and_bivalens(&mut types);
    let enum_def = DefId(1);
    let variant = DefId(2);
    let program = ordered_variant_program(
        &mut types,
        enum_def,
        variant,
        vec![MirAggregateItem::Operand(MirOperand::Constant(
            MirConstant::Int(7),
        ))],
    );
    let context = ordered_variant_context(
        &types,
        enum_def,
        variant,
        vec![(Symbol(0), number), (Symbol(1), bivalens)],
    );
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("does not match variant payload arity")),
        "expected the missing payload operand rejected, got: {errors:?}"
    );
}

#[test]
fn ordered_variant_aggregate_rejects_extra_payload_operand() {
    let mut types = TypeTable::new();
    let (number, bivalens) = number_and_bivalens(&mut types);
    let enum_def = DefId(1);
    let variant = DefId(2);
    let program = ordered_variant_program(
        &mut types,
        enum_def,
        variant,
        vec![
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(7))),
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(true))),
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(9))),
        ],
    );
    let context = ordered_variant_context(
        &types,
        enum_def,
        variant,
        vec![(Symbol(0), number), (Symbol(1), bivalens)],
    );
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("does not match variant payload arity")),
        "expected the extra payload operand rejected, got: {errors:?}"
    );
}

#[test]
fn ordered_variant_aggregate_rejects_payload_type_mismatch() {
    let mut types = TypeTable::new();
    let (number, _) = number_and_bivalens(&mut types);
    let enum_def = DefId(1);
    let variant = DefId(2);
    let program = ordered_variant_program(
        &mut types,
        enum_def,
        variant,
        vec![MirAggregateItem::Operand(MirOperand::Constant(
            MirConstant::Bool(true),
        ))],
    );
    let context = ordered_variant_context(&types, enum_def, variant, vec![(Symbol(0), number)]);
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("enum variant aggregate element type mismatch")),
        "expected the payload type mismatch rejected, got: {errors:?}"
    );
}

#[test]
fn ordered_variant_aggregate_rejects_payload_spread() {
    let mut types = TypeTable::new();
    let (number, _) = number_and_bivalens(&mut types);
    let enum_def = DefId(1);
    let variant = DefId(2);
    let program = ordered_variant_program(
        &mut types,
        enum_def,
        variant,
        vec![MirAggregateItem::Spread(MirOperand::Constant(
            MirConstant::Int(7),
        ))],
    );
    let context = ordered_variant_context(&types, enum_def, variant, vec![(Symbol(0), number)]);
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("enum variant aggregate spread is unsupported")),
        "expected the payload spread rejected, got: {errors:?}"
    );
}
