use super::*;

/// Drive recursive specialization through the package worklist, not admission in isolation.
#[test]
fn monomorphization_runaway_package() {
    use radix_mir::{MirBlock, MirBlockId, MirStatement, MirTerminator};
    use radix_syntax::GenericParamKind;

    for growing in [false, true] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let name = interner.intern("T");
        let param = types.intern(Type::Param(name));
        let child = if growing { types.array(param) } else { param };
        let initial = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
        // Read-only substitution needs the nested concrete types already in the arena.
        let mut concrete = initial;
        if growing {
            for _ in 0..=MAX_MONOMORPHIZATIONS {
                concrete = types.array(concrete);
            }
        }
        let unit_ty = types.primitive(Primitive::Void);
        let span = Span::default();
        let source = DefId(42);
        let make_function = |id, source, arg| MirFunction {
            id: MirFunctionId(id),
            source,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                span,
                statements: vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::definition_with_type_args(DefId(42), vec![MirType::semantic(arg)]),
                        args: vec![],
                    },
                    span,
                }],
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
            }],
            return_ty: MirType::semantic(unit_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let template = make_function(1, Some(source), child);
        let mut program = MirProgram { functions: vec![make_function(0, None, initial)] };
        let params = vec![MirGenericParam { name, kind: GenericParamKind::Type, runtime_witness: None }];
        let mut state = PackageInstantiate {
            types: &mut types,
            type_index: ExistingTypeIndex::default(),
            interner: &interner,
            struct_metadata: None,
            templates: FxHashMap::from_iter([(source, template)]),
            synthetic_templates: Default::default(),
            prelaunch_templates: Default::default(),
            template_prelaunch_by_source: Default::default(),
            instantiated_prelaunches: Default::default(),
            generic_params: FxHashMap::from_iter([(source, params)]),
            tensor_limes_templates: Default::default(),
            sort_direction_templates: vec![],
            tensor_policy_templates: vec![],
            tensor_edge_policy_providers: vec![],
            function_ids_by_source: Default::default(),
            require_tensor_edge_resolution: false,
            instance_index: Default::default(),
            new_instance_count: 0,
            monomorphizations: vec![],
            next_id: MirFunctionId(2),
            errors: vec![],
            created: vec![],
            imported_devices: ImportedDeviceIndex::from_routes([]),
            device_registrations: vec![],
            registered_device_keys: Default::default(),
        };
        state.rewrite_program(&mut program);
        if growing {
            assert_eq!(state.errors.len(), 1);
            assert_eq!(
                state.errors[0].issue,
                "invalid_mir_generic_monomorphization_limit_exceeded_1024"
            );
            assert_eq!(state.new_instance_count, MAX_MONOMORPHIZATIONS);
            assert_eq!(state.instance_index.len(), MAX_MONOMORPHIZATIONS);
            assert_eq!(state.monomorphizations.len(), MAX_MONOMORPHIZATIONS);
            assert_eq!(state.created.len(), MAX_MONOMORPHIZATIONS);
        } else {
            assert!(state.errors.is_empty(), "{:?}", state.errors);
            assert_eq!(state.monomorphizations.len(), 1);
            assert_eq!(state.created.len(), 1);
            let MirStatementKind::Call { callee: MirCallee::Function(target), .. } =
                &state.created[0].blocks[0].statements[0].kind
            else {
                panic!("recursive call was not rewritten");
            };
            assert_eq!(*target, state.created[0].id);
        }
    }
}

/// The internal axis-permutation carrier survives the real package
/// specialization path — substitution and package finalization in one walk —
/// unchanged: the retained instance keeps map `[1,0]` with substituted types.
#[test]
fn tensor_permute_axis_correspondence_survives_package_specialization() {
    use radix_mir::{MirBlock, MirBlockId, MirConstant, MirRuntimeCall, MirStatement, MirTensorPermute, MirTerminator};
    use radix_syntax::GenericParamKind;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let n_name = interner.intern("N");
    let m_name = interner.intern("M");
    let n_ty = types.intern(Type::Param(n_name));
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let span = Span::default();
    let source = DefId(42);
    let permute_map = [1u8, 0];

    // Template staging an internal runtime call.
    let template = MirFunction {
        id: MirFunctionId(1),
        source: Some(source),
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorPermute(MirTensorPermute::from_usizes(&[1usize, 0]).unwrap()),
                        args: vec![MirOperand::Constant(MirConstant::Int(1))],
                        return_ty: MirType::semantic(n_ty),
                    },
                },
                span,
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    // A concrete caller requests the instance at `N = M = i32`.
    let root = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::definition_with_type_args(
                        source,
                        vec![MirType::semantic(i32_ty), MirType::semantic(i32_ty)],
                    ),
                    args: vec![],
                },
                span,
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let params = vec![
        MirGenericParam { name: n_name, kind: GenericParamKind::Type, runtime_witness: None },
        MirGenericParam { name: m_name, kind: GenericParamKind::Type, runtime_witness: None },
    ];
    let mut program = MirProgram { functions: vec![root] };
    let mut state = PackageInstantiate {
        types: &mut types,
        type_index: ExistingTypeIndex::default(),
        interner: &interner,
        struct_metadata: None,
        templates: FxHashMap::from_iter([(source, template)]),
        synthetic_templates: Default::default(),
        prelaunch_templates: Default::default(),
        template_prelaunch_by_source: Default::default(),
        instantiated_prelaunches: Default::default(),
        generic_params: FxHashMap::from_iter([(source, params)]),
        tensor_limes_templates: Default::default(),
        sort_direction_templates: vec![],
        tensor_policy_templates: vec![],
        tensor_edge_policy_providers: vec![],
        function_ids_by_source: Default::default(),
        require_tensor_edge_resolution: false,
        instance_index: Default::default(),
        new_instance_count: 0,
        monomorphizations: vec![],
        next_id: MirFunctionId(2),
        errors: vec![],
        created: vec![],
        imported_devices: ImportedDeviceIndex::from_routes([]),
        device_registrations: vec![],
        registered_device_keys: Default::default(),
    };
    state.rewrite_program(&mut program);
    assert!(state.errors.is_empty(), "{:?}", state.errors);
    assert_eq!(state.created.len(), 1, "the instance is retained");
    let instance = &state.created[0];
    let MirStatementKind::RuntimeCall { call, .. } = &instance.blocks[0].statements[0].kind else {
        panic!("instance lost its runtime call");
    };
    let MirIntrinsic::TensorPermute(payload) = &call.intrinsic else {
        panic!("instance intrinsic is not TensorPermute");
    };
    assert_eq!(payload.as_slice(), &permute_map, "package specialization keeps the map");
    assert!(
        !type_contains_param(state.types, call.return_ty.semantic_id()),
        "package substitution replaced the generic parameter"
    );
}
