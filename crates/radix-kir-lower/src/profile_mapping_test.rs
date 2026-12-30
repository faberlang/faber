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
