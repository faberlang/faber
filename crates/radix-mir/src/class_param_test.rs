use super::*;
use crate::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocal, MirParam,
    MirRuntimeCall, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirValue, MirValueId,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

#[test]
fn class_param_use_strips_dead_fields_and_separates_tensors_from_uniforms() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Fractus,
        radix_types::NumericWidth::F32,
    ));
    let vec_shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, vec_shape));
    let def_id = DefId(99);
    let struct_ty = types.intern(Type::Struct(def_id));

    let mut interner = Interner::new();
    let live_u = interner.intern("live_u");
    let dead_u = interner.intern("dead_u");
    let live_t = interner.intern("live_t");
    let dead_t = interner.intern("dead_t");
    let writable_t = interner.intern("writable_t");

    let mut validation = MirValidationContext::new(&types);
    validation
        .struct_field_order
        .insert(def_id, vec![live_u, dead_u, live_t, dead_t, writable_t]);
    let mut fields = FxHashMap::default();
    fields.insert(live_u, MirType::semantic(f32_ty));
    fields.insert(dead_u, MirType::semantic(f32_ty));
    fields.insert(live_t, MirType::semantic(tensor_ty));
    fields.insert(dead_t, MirType::semantic(tensor_ty));
    fields.insert(writable_t, MirType::semantic(tensor_ty));
    validation.struct_fields.insert(def_id, fields);
    let mut muts = FxHashSet::default();
    muts.insert(writable_t);
    validation.mutable_struct_fields.insert(def_id, muts);

    let span = Span::default();
    let p_local = MirLocalId(0);
    let tmp_local = MirLocalId(1);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: p_local,
            name: None,
            ty: MirType::semantic(struct_ty),
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![
            MirLocal {
                id: p_local,
                name: None,
                ty: MirType::semantic(struct_ty),
                mutable: false,
                span,
            },
            MirLocal {
                id: tmp_local,
                name: None,
                ty: MirType::semantic(f32_ty),
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(tmp_local),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(p_local),
                                projections: vec![MirProjection::Field(live_u)],
                            })),
                            ty: MirType::semantic(f32_ty),
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(p_local),
                            projections: vec![
                                MirProjection::Field(writable_t),
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            ],
                        },
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(p_local),
                                projections: vec![
                                    MirProjection::Field(live_t),
                                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                                ],
                            })),
                            ty: MirType::semantic(f32_ty),
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Vacuum)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };

    let uses = collect_class_param_uses(&function, &validation);
    let info = uses.get(&p_local).expect("class use recorded");
    assert_eq!(info.uniform_fields, vec![live_u]);
    assert_eq!(info.tensor_fields.len(), 2);
    assert_eq!(info.tensor_fields[0].field, live_t);
    assert!(!info.tensor_fields[0].writable);
    assert!(!info.tensor_fields[0].written_in_body);
    assert_eq!(info.tensor_fields[1].field, writable_t);
    assert!(info.tensor_fields[1].writable);
    assert!(info.tensor_fields[1].written_in_body);
}

fn class_function(
    struct_ty: MirType,
    return_ty: MirType,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
) -> MirFunction {
    let span = Span::default();
    let param_local = MirLocalId(0);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_local,
            name: None,
            ty: struct_ty,
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![MirLocal {
            id: param_local,
            name: None,
            ty: struct_ty,
            mutable: false,
            span,
        }],
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    }
}

fn class_stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn class_value(id: u32, operand: MirOperand, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind: MirValueKind::Operand(operand),
        ty,
        span: Span::default(),
    }
}

#[test]
fn class_param_use_tracks_direct_alias_call_and_tensor_set_writes() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Fractus,
        radix_types::NumericWidth::F32,
    ));
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    let struct_def = DefId(101);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let vacuum_ty = types.primitive(Primitive::Vacuum);

    let mut interner = Interner::new();
    let direct = interner.intern("direct");
    let via_set = interner.intern("via_set");
    let via_call = interner.intern("via_call");
    let via_copy_into = interner.intern("via_copy_into");
    let readonly = interner.intern("readonly");
    let mut validation = MirValidationContext::new(&types);
    validation.struct_field_order.insert(
        struct_def,
        vec![direct, via_set, via_call, via_copy_into, readonly],
    );
    validation.struct_fields.insert(
        struct_def,
        [direct, via_set, via_call, via_copy_into, readonly]
            .into_iter()
            .map(|field| (field, MirType::semantic(tensor_ty)))
            .collect(),
    );
    validation.mutable_struct_fields.insert(
        struct_def,
        [direct, via_set, via_call, via_copy_into]
            .into_iter()
            .collect(),
    );

    let param = MirLocalId(0);
    let field_place = |field| MirPlace {
        base: MirPlaceBase::Local(param),
        projections: vec![MirProjection::Field(field)],
    };
    let temp_place = |temp| MirPlace {
        base: MirPlaceBase::Temp(MirTempId(temp)),
        projections: Vec::new(),
    };
    let temps = (0..3)
        .map(|id| MirTemp {
            id: MirTempId(id),
            ty: MirType::semantic(tensor_ty),
            span: Span::default(),
        })
        .collect();
    let statements = vec![
        class_stmt(MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(param),
                projections: vec![
                    MirProjection::Field(direct),
                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                ],
            },
            value: class_value(
                0,
                MirOperand::Constant(MirConstant::Int(1)),
                MirType::semantic(f32_ty),
            ),
        }),
        class_stmt(MirStatementKind::Assign {
            place: temp_place(0),
            value: class_value(
                1,
                MirOperand::Place(field_place(via_set)),
                MirType::semantic(tensor_ty),
            ),
        }),
        class_stmt(MirStatementKind::RuntimeCall {
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShift),
                args: vec![MirOperand::Temp(MirTempId(0))],
                return_ty: MirType::semantic(tensor_ty),
            },
            destination: Some(temp_place(1)),
        }),
        class_stmt(MirStatementKind::RuntimeCall {
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                args: vec![MirOperand::Temp(MirTempId(1))],
                return_ty: MirType::semantic(vacuum_ty),
            },
            destination: None,
        }),
        class_stmt(MirStatementKind::Assign {
            place: temp_place(2),
            value: class_value(
                2,
                MirOperand::Place(field_place(via_call)),
                MirType::semantic(tensor_ty),
            ),
        }),
        class_stmt(MirStatementKind::Call {
            callee: MirCallee::definition(DefId(102)),
            destination: None,
            args: vec![MirOperand::Temp(MirTempId(2))],
        }),
        class_stmt(MirStatementKind::RuntimeCall {
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
                args: vec![MirOperand::Place(field_place(via_copy_into))],
                return_ty: MirType::semantic(vacuum_ty),
            },
            destination: None,
        }),
        class_stmt(MirStatementKind::RuntimeCall {
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                args: vec![
                    MirOperand::Place(field_place(readonly)),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                return_ty: MirType::semantic(f32_ty),
            },
            destination: None,
        }),
    ];
    let function = class_function(
        MirType::semantic(struct_ty),
        MirType::semantic(vacuum_ty),
        temps,
        statements,
    );
    let uses = collect_class_param_uses(&function, &validation);
    let info = uses.get(&param).expect("class use recorded");
    for field in [direct, via_set, via_call, via_copy_into] {
        assert!(info.written_fields.contains(&field));
        assert!(info.tensor_field(field).unwrap().written_in_body);
    }
    assert!(info.used_fields.contains(&readonly));
    assert!(!info.written_fields.contains(&readonly));
    assert!(!info.whole_used);
}

#[test]
fn class_param_use_whole_escape_writes_mutable_tensor_fields_only() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Fractus,
        radix_types::NumericWidth::F32,
    ));
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    let struct_def = DefId(103);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let vacuum_ty = types.primitive(Primitive::Vacuum);
    let mut interner = Interner::new();
    let mutable = interner.intern("mutable");
    let readonly = interner.intern("readonly");
    let mut validation = MirValidationContext::new(&types);
    validation
        .struct_field_order
        .insert(struct_def, vec![mutable, readonly]);
    validation.struct_fields.insert(
        struct_def,
        [
            (mutable, MirType::semantic(tensor_ty)),
            (readonly, MirType::semantic(tensor_ty)),
        ]
        .into_iter()
        .collect(),
    );
    validation
        .mutable_struct_fields
        .insert(struct_def, [mutable].into_iter().collect());

    let param = MirLocalId(0);
    let mut function = class_function(
        MirType::semantic(struct_ty),
        MirType::semantic(vacuum_ty),
        Vec::new(),
        Vec::new(),
    );
    function.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::definition(DefId(104)),
        args: vec![MirOperand::Place(MirPlace::local(param))],
        ok_block: MirBlockId(1),
        error_place: MirPlace::local(MirLocalId(9)),
        error_block: MirBlockId(2),
    };
    let uses = collect_class_param_uses(&function, &validation);
    let info = uses.get(&param).expect("class use recorded");
    assert!(info.whole_used);
    assert!(info.written_fields.contains(&mutable));
    assert!(info.tensor_field(mutable).unwrap().written_in_body);
    assert!(!info.written_fields.contains(&readonly));

    let alias_only = class_function(
        MirType::semantic(struct_ty),
        MirType::semantic(vacuum_ty),
        vec![MirTemp {
            id: MirTempId(0),
            ty: MirType::semantic(struct_ty),
            span: Span::default(),
        }],
        vec![class_stmt(MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Temp(MirTempId(0)),
                projections: Vec::new(),
            },
            value: class_value(
                0,
                MirOperand::Place(MirPlace::local(param)),
                MirType::semantic(struct_ty),
            ),
        })],
    );
    let alias_uses = collect_class_param_uses(&alias_only, &validation);
    let alias_info = alias_uses.get(&param).expect("class use recorded");
    assert!(!alias_info.whole_used);
    assert!(alias_info.used_fields.is_empty());
    assert!(alias_info.written_fields.is_empty());

    // Returning, storing, and aggregating a whole parameter (including an alias)
    // can expose its mutable tensor fields to code outside this function.
    let mut returned = alias_only.clone();
    returned.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
    let stored = class_function(
        MirType::semantic(struct_ty),
        MirType::semantic(vacuum_ty),
        Vec::new(),
        vec![class_stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: class_value(
                2,
                MirOperand::Place(MirPlace::local(param)),
                MirType::semantic(struct_ty),
            ),
        })],
    );
    let mut aggregated = alias_only.clone();
    aggregated.blocks[0]
        .statements
        .push(class_stmt(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(1)),
            aggregate: crate::MirAggregate {
                kind: crate::MirAggregateKind::Tuple,
                ty: MirType::semantic(struct_ty),
                fields: crate::MirAggregateFields::Ordered(vec![crate::MirAggregateItem::Operand(
                    MirOperand::Temp(MirTempId(0)),
                )]),
            },
        }));
    for escaped in [&returned, &stored, &aggregated] {
        let uses = collect_class_param_uses(escaped, &validation);
        let info = uses.get(&param).expect("class use recorded");
        assert!(info.whole_used);
        assert!(info.written_fields.contains(&mutable));
        assert!(!info.written_fields.contains(&readonly));
    }

    let field_alias_only = class_function(
        MirType::semantic(struct_ty),
        MirType::semantic(vacuum_ty),
        vec![MirTemp {
            id: MirTempId(0),
            ty: MirType::semantic(tensor_ty),
            span: Span::default(),
        }],
        vec![class_stmt(MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: class_value(
                1,
                MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(param),
                    projections: vec![MirProjection::Field(mutable)],
                }),
                MirType::semantic(tensor_ty),
            ),
        })],
    );
    let field_alias_uses = collect_class_param_uses(&field_alias_only, &validation);
    let field_alias_info = field_alias_uses.get(&param).expect("class use recorded");
    assert!(field_alias_info.used_fields.contains(&mutable));
    assert!(field_alias_info.written_fields.is_empty());
}
