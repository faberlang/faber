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
                        callee: MirCallee::definition_with_type_args(
                            DefId(42),
                            vec![MirType::semantic(arg)],
                        ),
                        args: vec![],
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
            }],
            return_ty: MirType::semantic(unit_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let template = make_function(1, Some(source), child);
        let mut program = MirProgram {
            functions: vec![make_function(0, None, initial)],
        };
        let params = vec![MirGenericParam {
            name,
            kind: GenericParamKind::Type,
            runtime_witness: None,
        }];
        let mut state = PackageInstantiate {
            types: &mut types,
            type_index: ExistingTypeIndex::default(),
            interner: &interner,
            struct_metadata: None,
            templates: FxHashMap::from_iter([(source, template)]),
            synthetic_templates: Default::default(),
            closure_envs: Default::default(),
            prelaunch_templates: Default::default(),
            template_prelaunch_by_source: Default::default(),
            instantiated_prelaunches: Default::default(),
            generic_params: FxHashMap::from_iter([(source, params)]),
            tensor_limes_templates: Default::default(),
            sort_direction_templates: vec![],
            tensor_policy_templates: vec![],
            tensor_policy_helper_templates: vec![],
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
            let MirStatementKind::Call {
                callee: MirCallee::Function(target),
                ..
            } = &state.created[0].blocks[0].statements[0].kind
            else {
                panic!("recursive call was not rewritten");
            };
            assert_eq!(*target, state.created[0].id);
        }
    }
}

/// The internal axis-permutation carrier survives the real package
/// specialization path — substitution and package finalization in one walk —
/// unchanged: a template transposing a tensor operand of shape `[N, M]` to a
/// `[M, N]` result with map `[1,0]`, specialized at `N = M = 4` through a
/// tensor argument witness, keeps the map and its operand while the tensor
/// shapes substitute to the concrete `[4, 4]` witness in the retained instance.
#[test]
fn tensor_permute_axis_correspondence_survives_package_specialization() {
    use radix_mir::{
        MirBlock, MirBlockId, MirLocal as MirLocalDecl, MirLocalId, MirParamMode, MirRuntimeCall,
        MirStatement, MirTensorPermute, MirTerminator,
    };
    use radix_syntax::GenericParamKind;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let n_name = interner.intern("N");
    let m_name = interner.intern("M");
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    // Tensor shapes `[N, M]`, its transpose `[M, N]`, and the concrete
    // `N = M = 4` witness the caller specializes at.
    let axis_n = types.intern_index(IndexExpr::Param(n_name));
    let axis_m = types.intern_index(IndexExpr::Param(m_name));
    let shape_nm = types.intern_index(IndexExpr::Tuple(vec![axis_n, axis_m]));
    let shape_mn = types.intern_index(IndexExpr::Tuple(vec![axis_m, axis_n]));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape_44 = types.intern_index(IndexExpr::Tuple(vec![four, four]));
    let tensor_nm = types.tensor_with_shape(i32_ty, shape_nm);
    let tensor_mn = types.tensor_with_shape(i32_ty, shape_mn);
    let tensor_44 = types.tensor_with_shape(i32_ty, shape_44);
    let span = Span::default();
    let source = DefId(42);
    let permute_map = [1u8, 0];

    // Template whose tensor-typed parameter stages the permutation of its
    // `[N, M]` operand to a `[M, N]` result.
    let template = MirFunction {
        id: MirFunctionId(1),
        source: Some(source),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: MirType::semantic(tensor_nm),
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocalDecl {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(tensor_nm),
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorPermute(
                            MirTensorPermute::from_usizes(&[1usize, 0]).unwrap(),
                        ),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: MirType::semantic(tensor_mn),
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    // A concrete caller holds a `[4, 4]` tensor (the `N = M` witness) and
    // requests the instance through an argument witness, with no explicit
    // generic arguments.
    let root = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocalDecl {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(tensor_44),
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::definition_with_type_args(source, vec![]),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let params = vec![
        MirGenericParam {
            name: n_name,
            kind: GenericParamKind::Size,
            runtime_witness: None,
        },
        MirGenericParam {
            name: m_name,
            kind: GenericParamKind::Size,
            runtime_witness: None,
        },
    ];
    let mut program = MirProgram {
        functions: vec![root],
    };
    let mut state = PackageInstantiate {
        types: &mut types,
        type_index: ExistingTypeIndex::default(),
        interner: &interner,
        struct_metadata: None,
        templates: FxHashMap::from_iter([(source, template)]),
        synthetic_templates: Default::default(),
        closure_envs: Default::default(),
        prelaunch_templates: Default::default(),
        template_prelaunch_by_source: Default::default(),
        instantiated_prelaunches: Default::default(),
        generic_params: FxHashMap::from_iter([(source, params)]),
        tensor_limes_templates: Default::default(),
        sort_direction_templates: vec![],
        tensor_policy_templates: vec![],
        tensor_policy_helper_templates: vec![],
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
    assert_eq!(
        payload.as_slice(),
        &permute_map,
        "package specialization keeps the map"
    );
    assert_eq!(
        call.args,
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        "package specialization keeps the tensor operand"
    );
    assert!(
        !type_contains_param(state.types, call.return_ty.semantic_id()),
        "package substitution and finalization replaced the shape parameters"
    );
    let Type::Tensor(element, shape) = state.types.get(call.return_ty.semantic_id()) else {
        panic!("instance result type is not a tensor");
    };
    assert_eq!(
        *element, i32_ty,
        "result element type is the concrete witness"
    );
    assert_eq!(
        state.types.get_index(*shape),
        &IndexExpr::Tuple(vec![four, four]),
        "result `[M, N]` resolves to the `[4, 4]` witness"
    );
    let Type::Tensor(_, parameter_shape) = state.types.get(instance.params[0].ty.semantic_id())
    else {
        panic!("instance parameter type is not a tensor");
    };
    assert_eq!(
        state.types.get_index(*parameter_shape),
        &IndexExpr::Tuple(vec![four, four]),
        "parameter `[N, M]` resolves to the `[4, 4]` witness"
    );
    let Type::Tensor(_, local_shape) = state.types.get(instance.locals[0].ty.semantic_id()) else {
        panic!("instance local type is not a tensor");
    };
    assert_eq!(
        state.types.get_index(*local_shape),
        &IndexExpr::Tuple(vec![four, four]),
        "local `[N, M]` storage resolves to the `[4, 4]` witness"
    );
}

/// Source-less helper policy sites resolve from the parent instance when cloned.
#[test]
fn synthetic_helper_tensor_policy_resolves_from_parent_bindings() {
    use radix_mir::{
        MirBlock, MirBlockId, MirCollectionOp, MirPlace, MirRuntimeCall, MirStatement, MirTemp,
        MirTempId, MirTerminator,
    };

    for (word, policy_op, placeholder, expected) in [
        (
            "half",
            MirTensorPolicyOp::RopeLayout,
            MirCollectionOp::TensorRope,
            MirCollectionOp::TensorRopeHalf,
        ),
        (
            "full",
            MirTensorPolicyOp::SoftmaxMask,
            MirCollectionOp::TensorSoftmax,
            MirCollectionOp::TensorSoftmax,
        ),
        (
            "causal",
            MirTensorPolicyOp::SoftmaxMask,
            MirCollectionOp::TensorSoftmax,
            MirCollectionOp::TensorCausalMaskedSoftmax,
        ),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let layout = interner.intern("Layout");
        let policy = interner.intern(word);
        let span = Span::default();
        let unit_ty = types.primitive(Primitive::Void);
        let value_ty = MirType::semantic(unit_ty);
        let destination = MirTempId(0);
        let helper = MirFunction {
            id: MirFunctionId(1),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![MirTemp {
                id: destination,
                ty: value_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                span,
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(destination)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(placeholder),
                            args: vec![],
                            return_ty: value_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
            }],
            return_ty: value_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let helper_id = helper.id;
        let mut state = PackageInstantiate {
            types: &mut types,
            type_index: ExistingTypeIndex::default(),
            interner: &interner,
            struct_metadata: None,
            templates: Default::default(),
            synthetic_templates: FxHashMap::from_iter([(helper_id, helper)]),
            closure_envs: Default::default(),
            prelaunch_templates: Default::default(),
            template_prelaunch_by_source: Default::default(),
            instantiated_prelaunches: Default::default(),
            generic_params: Default::default(),
            tensor_limes_templates: Default::default(),
            sort_direction_templates: vec![],
            tensor_policy_templates: vec![],
            tensor_policy_helper_templates: vec![MirTensorPolicyHelperTemplate {
                helper: helper_id,
                destination: crate::MirTensorPolicyDestination::Temp(destination),
                policy_param: layout,
                policy_map: Vec::new(),
                op: policy_op,
            }],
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
        let mut policy_bindings = MirPolicyBindings::default();
        policy_bindings.insert(layout, policy);
        let mut callee = MirCallee::Function(helper_id);
        let mut specialized = FxHashMap::default();
        assert!(state.specialize_synthetic_callee(
            &mut callee,
            &MirGenericBindings::default(),
            &policy_bindings,
            span,
            &mut specialized,
        ));
        assert!(
            state.errors.is_empty(),
            "unexpected errors: {:?}",
            state.errors
        );
        let clone = state.created.first().expect("one cloned helper");
        let op = clone
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                    MirIntrinsic::Collection(op) => Some(op),
                    _ => None,
                },
                _ => None,
            })
            .expect("helper keeps its collection call");
        assert_eq!(op, expected, "policy {word}");
    }
}

/// A package call cannot turn an unchecked projection into a scalar size witness.
#[test]
fn assoc_size_projection_package_refuses_missing_witness() {
    use radix_mir::{MirBlock, MirBlockId, MirStatement, MirTerminator};
    use radix_syntax::GenericParamKind;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern("D");
    let projection_name = radix_types::spell_assoc_size("M", "N");
    interner.intern(&projection_name);
    let marker = interner.intern(&radix_types::spell_explicit_size(&projection_name));
    let projection = types.intern(Type::Param(marker));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let source = DefId(42);
    let function = |id, source, statements| MirFunction {
        id: MirFunctionId(id),
        source,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
        }],
        return_ty: unit,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let template = function(1, Some(source), vec![]);
    let call = MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::definition_with_type_args(
                source,
                vec![MirType::semantic(projection)],
            ),
            args: vec![],
        },
        span,
    };
    let mut program = MirProgram {
        functions: vec![function(0, None, vec![call])],
    };
    let params = vec![(
        source,
        vec![MirGenericParam {
            name,
            kind: GenericParamKind::Size,
            runtime_witness: None,
        }],
    )];
    let errors = instantiate_merged_generic_calls(
        &mut program,
        &[template],
        &params,
        &mut types,
        &interner,
        None,
    )
    .expect_err("unchecked projection must be refused");
    assert!(
        errors
            .iter()
            .any(|error| error.issue
                == "invalid_mir_associated_size_projection_has_no_checked_witness"),
        "{errors:?}"
    );
}
