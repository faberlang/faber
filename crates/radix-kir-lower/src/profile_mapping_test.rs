use super::mapping_point_type;
use radix_hir::DefId;
use radix_types::{Primitive, SpaceRef, Type, TypeTable};

#[test]
fn function_space_device_type_admission_distinguishes_mapping_from_ordinary_points() {
    let mut types = TypeTable::new();
    let mapping = DefId(4);
    types.register_space_mapping(
        mapping,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Named(DefId(1)),
            codomain: SpaceRef::Named(DefId(2)),
            alias: None,
        },
    );
    let mapped = types.intern(Type::Point(SpaceRef::Named(mapping)));
    let ordinary = types.intern(Type::Point(SpaceRef::Named(DefId(1))));
    let nested = types.intern(Type::Array(mapped));
    let direct = types.intern(Type::Point(SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(DefId(1))),
        codomain: Box::new(SpaceRef::Named(DefId(2))),
    }));
    assert!(mapping_point_type(mapped, &types));
    assert!(mapping_point_type(nested, &types));
    assert!(mapping_point_type(direct, &types));
    assert!(!mapping_point_type(ordinary, &types));
    assert!(!mapping_point_type(types.primitive(Primitive::Int), &types));
}

#[test]
fn function_space_device_profile_refusal_names_target() {
    let mut types = TypeTable::new();
    let mapped = types.intern(Type::Point(SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(DefId(1))),
        codomain: Box::new(SpaceRef::Named(DefId(2))),
    }));
    let mut function = radix_mir::MirFunction {
        id: radix_mir::MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: radix_mir::MirType::semantic(mapped),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: radix_lexer::Span::default(),
    };
    for target in [radix_kir::Target::metal(), radix_kir::Target::wgsl()] {
        let error = super::reject_mapping_values(&function, &types, &target).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("function_space_device_value_not_yet")
                && message.contains(&target.id.0),
            "{message}"
        );
    }
    function.return_ty = radix_mir::MirType::semantic(types.primitive(Primitive::Int));
    assert!(super::reject_mapping_values(&function, &types, &radix_kir::Target::metal()).is_ok());
}

#[test]
fn function_space_device_uses_source_metadata_when_emission_snapshot_loses_it() {
    let mut base = TypeTable::new();
    let mapping = DefId(77);
    base.register_space_mapping(
        mapping,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Named(DefId(1)),
            codomain: SpaceRef::Named(DefId(2)),
            alias: None,
        },
    );
    let mapped = base.intern(Type::Point(SpaceRef::Named(mapping)));
    let int = base.primitive(Primitive::Int);
    let restored = TypeTable::from_snapshot(base.snapshot()).unwrap();
    assert!(restored.space_mapping(mapping).is_none());
    let mut source = radix_mir::MirFunction {
        id: radix_mir::MirFunctionId(1),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: radix_mir::MirType::semantic(mapped),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: radix_lexer::Span::default(),
    };
    let emission = source.clone();
    let target = radix_kir::Target::metal();
    let error = super::reject_source_and_emission_mapping_values(
        Some(&source),
        &base,
        &emission,
        &restored,
        &target,
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("function_space_device_value_not_yet")
    );
    // A projected point with a numerically equal nominal ID is not classified using an
    // unrelated source's metadata; no cross-arena DefId equivalence is inferred.
    source.return_ty = radix_mir::MirType::semantic(int);
    assert!(
        super::reject_source_and_emission_mapping_values(
            Some(&source),
            &base,
            &emission,
            &restored,
            &target
        )
        .is_ok()
    );
}

fn register_range_domain(types: &mut TypeTable, id: u32, count: u64) -> SpaceRef {
    use radix_types::space::{
        SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr,
    };
    let extent = types.intern_index(radix_types::IndexExpr::Literal(count));
    let axis = SpaceAxisSpec {
        def_id: DefId(id + 100),
        origin: None,
        name: radix_lexer::Symbol(id),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::Int(i128::from(count)),
            inclusive: false,
            step: 1,
        },
        extent,
        requires_runtime_uniqueness_check: false,
    };
    types.register_space_domain(
        DefId(id),
        SpaceDomainSpec {
            space_def_id: DefId(id),
            type_param_names: vec![],
            axes: vec![axis],
            methods: vec![],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    SpaceRef::Named(DefId(id))
}

#[test]
fn function_space_device_profile_classifies_while_keeping_refusal_intact() {
    use radix_types::space_mapping_device::{
        BoundedMappingLayout, MappingCarrierWidth, MappingDeviceClass, MappingDigitOrder,
    };
    let mut types = TypeTable::new();
    let bit = register_range_domain(&mut types, 1, 2);
    let cell8 = register_range_domain(&mut types, 2, 8);
    let link = register_range_domain(&mut types, 3, 224);
    let board_ty = types.intern(Type::Point(SpaceRef::Mapping {
        domain: Box::new(cell8),
        codomain: Box::new(bit.clone()),
    }));
    let oversized_ty = types.intern(Type::Point(SpaceRef::Mapping {
        domain: Box::new(link),
        codomain: Box::new(bit),
    }));
    let mut function = radix_mir::MirFunction {
        id: radix_mir::MirFunctionId(1),
        source: None,
        name: None,
        params: vec![radix_mir::MirParam {
            local: radix_mir::MirLocalId(0),
            name: None,
            ty: radix_mir::MirType::semantic(oversized_ty),
            mode: radix_mir::MirParamMode::Owned,
            span: radix_lexer::Span::default(),
        }],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: radix_mir::MirType::semantic(board_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: radix_lexer::Span::default(),
    };
    let classes = super::classify_function_mappings(&function, &types);
    assert_eq!(
        classes,
        vec![
            MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
                input_count: 8,
                output_radix: 2,
                cardinality: 256,
                carrier: MappingCarrierWidth::U8,
                digit_order: MappingDigitOrder::LastInputFastest,
            }),
            MappingDeviceClass::OversizedCarrier {
                input_count: Some(radix_types::space_count::SpaceCount::from(224)),
                output_radix: Some(radix_types::space_count::SpaceCount::from(2)),
                digit_order: MappingDigitOrder::LastInputFastest,
            },
        ]
    );
    // Mapping ABI returns and parameters remain refused even when bounded.
    function.params.clear();
    for target in [radix_kir::Target::metal(), radix_kir::Target::wgsl()] {
        let error = super::reject_mapping_values(&function, &types, &target).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("function_space_device_value_not_yet")
        );
    }
    let int_ty = types.primitive(Primitive::Int);
    let mut bounded_param = function.clone();
    bounded_param.return_ty = radix_mir::MirType::semantic(int_ty);
    bounded_param.params.push(radix_mir::MirParam {
        local: radix_mir::MirLocalId(0),
        name: None,
        ty: radix_mir::MirType::semantic(board_ty),
        mode: radix_mir::MirParamMode::Owned,
        span: radix_lexer::Span::default(),
    });
    assert!(
        super::reject_mapping_values(&bounded_param, &types, &radix_kir::Target::metal())
            .unwrap_err()
            .to_string()
            .contains("function_space_device_value_not_yet")
    );

    // A direct in-kernel bounded ordinal-table local with no ABI mapping or tagged
    // closure construction is admitted by the live mapping gate.
    let mut bounded_local = function.clone();
    bounded_local.return_ty = radix_mir::MirType::semantic(int_ty);
    bounded_local.locals.push(radix_mir::MirLocal {
        id: radix_mir::MirLocalId(0),
        name: None,
        ty: radix_mir::MirType::semantic(board_ty),
        mutable: false,
        span: radix_lexer::Span::default(),
    });
    assert!(
        super::reject_mapping_values(&bounded_local, &types, &radix_kir::Target::metal()).is_ok()
    );

    // Oversized (2^224) in-kernel local remains explicitly refused.
    let mut oversized_local = bounded_local.clone();
    oversized_local.locals[0].ty = radix_mir::MirType::semantic(oversized_ty);
    assert!(
        super::reject_mapping_values(&oversized_local, &types, &radix_kir::Target::metal())
            .unwrap_err()
            .to_string()
            .contains("function_space_device_value_not_yet")
    );

    // Nested mapping local remains explicitly refused even when bounded.
    let nested_board = types.intern(Type::Array(board_ty));
    let mut nested_local = bounded_local.clone();
    nested_local.locals[0].ty = radix_mir::MirType::semantic(nested_board);
    assert!(
        super::reject_mapping_values(&nested_local, &types, &radix_kir::Target::metal())
            .unwrap_err()
            .to_string()
            .contains("function_space_device_value_not_yet")
    );

    // A tagged/closure-backed 2-field point construction of bounded type remains refused.
    let mut closure_local = bounded_local;
    closure_local.blocks.push(radix_mir::MirBlock {
        id: radix_mir::MirBlockId(0),
        statements: vec![radix_mir::MirStatement {
            kind: radix_mir::MirStatementKind::Construct {
                destination: radix_mir::MirPlace::local(radix_mir::MirLocalId(0)),
                aggregate: radix_mir::MirAggregate {
                    kind: radix_mir::MirAggregateKind::Point,
                    ty: radix_mir::MirType::semantic(board_ty),
                    fields: radix_mir::MirAggregateFields::Ordered(vec![
                        radix_mir::MirAggregateItem::Operand(radix_mir::MirOperand::Constant(
                            radix_mir::MirConstant::Int(1),
                        )),
                        radix_mir::MirAggregateItem::Operand(radix_mir::MirOperand::Constant(
                            radix_mir::MirConstant::Int(0),
                        )),
                    ]),
                },
            },
            span: radix_lexer::Span::default(),
        }],
        terminator: radix_mir::MirTerminator {
            kind: radix_mir::MirTerminatorKind::Return(None),
            span: radix_lexer::Span::default(),
        },
        span: radix_lexer::Span::default(),
    });
    assert!(
        super::reject_mapping_values(&closure_local, &types, &radix_kir::Target::metal())
            .unwrap_err()
            .to_string()
            .contains("function_space_device_value_not_yet")
    );
}
