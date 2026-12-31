//! CLIF's internal carrier for an indexed finite mapping point.

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{MirBlock, MirLocal};
use radix_types::{DefId, space::SpaceMappingSpec};

#[test]
fn mapping_point_carrier_lowers_tag_and_inf_projection() {
    let mut types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let inf = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let domain = SpaceRef::Named(DefId(1));
    let mapping_id = DefId(3);
    types.register_space_mapping(
        mapping_id,
        SpaceMappingSpec {
            type_param_names: vec![],
            domain: domain.clone(),
            codomain: domain.clone(),
            alias: None,
        },
    );
    let point = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(mapping_id))));
    let unknown = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(DefId(99)))));
    assert_eq!(rep_of(&types, point), Ok(Rep::Tuple));
    assert!(rep_of(&types, unknown).is_err());
    assert!(is_mapping_space_ref(
        &types,
        &SpaceRef::Mapping {
            domain: Box::new(domain.clone()),
            codomain: Box::new(domain),
        }
    ));
    assert_eq!(
        mapping_point_index(&MirOperand::Constant(MirConstant::Int(2))),
        None
    );

    let span = Span::default();
    let local = |id, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span,
    };
    let index = |id| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(id),
            ))],
        })
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, point), local(1, inf), local(2, inf)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: inf,
                                span,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Magnus(
                                        "340282366920938463463374607431768211457".to_owned(),
                                    ),
                                )),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Point,
                                ty: point,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                        MirLocalId(1),
                                    ))),
                                ]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: MirValue {
                                id: MirValueId(1),
                                ty: inf,
                                span,
                                kind: MirValueKind::Operand(index(1)),
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(index(0))),
                    span,
                },
                span,
            }],
            return_ty: int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    assert!(
        !lower_program(&input)
            .expect("mapping point object emission")
            .is_empty()
    );
    let array = MirType::semantic(types.array(point.semantic_id()));
    let config_id = DefId(4);
    let rule_sym = Interner::new().intern("rule");
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    types.register_space_domain(
        config_id,
        radix_types::SpaceDomainSpec {
            space_def_id: config_id,
            type_param_names: vec![],
            axes: vec![radix_types::SpaceAxisSpec {
                def_id: DefId(5),
                origin: None,
                name: rule_sym,
                order: 0,
                ty: point.semantic_id(),
                domain: radix_types::SpaceAxisDomain::Space(SpaceRef::Named(mapping_id)),
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: vec![],
            predicate: radix_types::SpacePredicateExpr::Value(radix_types::SpaceAxisValue::Bool(
                true,
            )),
        },
    );
    let config_point = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(config_id))));
    let mut routed_program = program.clone();
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));
    for ty in [point, array, config_point] {
        routed_program.functions[0].return_ty = ty;
        let verdict =
            crate::capability::classify_with_types_and_device(&routed_program, &types, &route);
        assert!(
            verdict
                .gaps()
                .iter()
                .any(|gap| gap.shape().contains("device mapping point ABI"))
        );
    }

    // Binary relation points share the compact (tag, inf) host carrier without
    // collapsing into mapping types, and remain refused on device routes.
    let rel_id = DefId(6);
    types.register_space_relation(
        rel_id,
        SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(DefId(1))),
            right: Box::new(SpaceRef::Named(DefId(1))),
        },
    );
    let rel_point = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(rel_id))));
    assert!(is_compact_point_space_ref(&types, &SpaceRef::Named(rel_id)));
    assert!(!is_mapping_space_ref(&types, &SpaceRef::Named(rel_id)));
    assert_eq!(rep_of(&types, rel_point), Ok(Rep::Tuple));
    let mut rel_program = program.clone();
    rel_program.functions[0].locals[0].ty = rel_point;
    rel_program.functions[0].blocks[0].statements[1].kind = MirStatementKind::Construct {
        destination: MirPlace::local(MirLocalId(0)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Point,
            ty: rel_point,
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            ]),
        },
    };
    let rel_input = ProgramInput {
        structs: &structs,
        program: &rel_program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    assert!(
        !lower_program(&rel_input)
            .expect("relation point object emission")
            .is_empty()
    );
    rel_program.functions[0].return_ty = rel_point;
    let rel_verdict =
        crate::capability::classify_with_types_and_device(&rel_program, &types, &route);
    assert!(
        rel_verdict
            .gaps()
            .iter()
            .any(|gap| gap.shape().contains("device mapping point ABI"))
    );
}
