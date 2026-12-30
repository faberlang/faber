use super::*;

#[test]
fn runtime_shape_conflicts_reach_tensors_inside_lists() {
    let mut types = TypeTable::new();
    let parameter = Symbol(10);
    let size_parameter = types.intern_index(IndexExpr::Param(parameter));
    let first_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(20))));
    let second_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(21))));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size_parameter, four]));
    let first_shape = types.intern_index(IndexExpr::Tuple(vec![first_origin, four]));
    let scalar = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let expected_tensor = types.tensor_with_shape(scalar, shape);
    let actual_tensor = types.tensor_with_shape(scalar, first_shape);
    let expected = types.array(expected_tensor);
    let actual = types.array(actual_tensor);
    let mut bindings = MirShapeBindings::default();
    bindings.insert(parameter, second_origin);
    let mut conflicts = Vec::new();

    collect_runtime_shape_conflicts(&types, expected, actual, &bindings, &mut conflicts);

    assert_eq!(conflicts, [RuntimeShapeConflict { parameter, axis: 0, applied_size: false }]);
}

#[test]
fn runtime_shape_conflicts_include_applied_class_sizes() {
    let mut types = TypeTable::new();
    let parameter = Symbol(11);
    let size_parameter = types.intern_index(IndexExpr::Param(parameter));
    let first_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(22))));
    let second_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(23))));
    let structure = types.intern(Type::Struct(DefId(24)));
    let expected = types.intern(Type::Applied(structure, vec![radix_types::AppliedArg::Size(size_parameter)]));
    let actual = types.intern(Type::Applied(structure, vec![radix_types::AppliedArg::Size(first_origin)]));
    let mut bindings = MirShapeBindings::default();
    bindings.insert(parameter, second_origin);
    let mut conflicts = Vec::new();

    collect_runtime_shape_conflicts(&types, expected, actual, &bindings, &mut conflicts);

    assert_eq!(conflicts, [RuntimeShapeConflict { parameter, axis: 0, applied_size: true }]);
}

#[test]
fn runtime_shape_check_can_authorize_a_class_field_witness() {
    let mut types = TypeTable::new();
    let parameter = Symbol(12);
    let field = Symbol(13);
    let witness = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
        parameter: 0,
        fields: vec![field],
        axis: 1,
    }));
    let first = MirShapeExpr::TensorFieldAxis { argument: 0, fields: vec![field], axis: 1 };
    let current = MirShapeExpr::TensorFieldAxis { argument: 1, fields: vec![field], axis: 1 };
    let check = MirShapeCheck {
        relations: vec![MirShapeRelation { left: first.clone(), right: current }],
        size_bindings: vec![MirShapeBinding { parameter: 0, witness: first }],
    };
    let params = [OrderedParam { name: parameter, kind: ParamKind::Magnitudo, runtime_witness: Some(witness) }];
    let conflicts = [RuntimeShapeConflict { parameter, axis: 0, applied_size: true }];

    assert!(shape_check_authorizes_runtime_conflicts(
        &types,
        Some(&check),
        &params,
        &conflicts,
        1
    ));
}

#[test]
fn float_shape_extent_checks_exact_u64_range() {
    assert_eq!(float_shape_extent(0.0), Some(0));
    assert_eq!(float_shape_extent(42.0), Some(42));
    assert_eq!(float_shape_extent(f64::from_bits(0x43ef_ffff_ffff_ffff)), Some(u64::MAX - 2047));
    assert_eq!(float_shape_extent(18_446_744_073_709_551_616.0), None);
    assert_eq!(float_shape_extent(1.5), None);
    assert_eq!(float_shape_extent(-1.0), None);
    assert_eq!(float_shape_extent(f64::INFINITY), None);
}

#[test]
fn affine_formal_axis_terms_are_stable_formal_carrier_witnesses() {
    let mut types = TypeTable::new();
    let axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let one_past = types.intern_index(IndexExpr::Affine { base: axis, offset: 1 });
    // `N` of `fn drop_one<size N>(tensor<f32, [N - 1]>)` is witnessed as `axis + 1`.
    assert!(formal_runtime_witness(&types, one_past));
    // A caller-local scalar binding is never a formal carrier, affine or not.
    let local = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(7))));
    let local_offset = types.intern_index(IndexExpr::Affine { base: local, offset: 1 });
    assert!(!formal_runtime_witness(&types, local));
    assert!(!formal_runtime_witness(&types, local_offset));
}

#[test]
fn field_axis_formal_witnesses_key_by_the_caller_origin() {
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let field = interner.intern("sc");
    // `C` of `fn feed<size C>(mut Session<size C> s)` is witnessed as the axis of
    // a tensor field inside the class argument, not a direct parameter axis.
    let field_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
        parameter: 0,
        fields: vec![field],
        axis: 1,
    }));
    let direct_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    // Both are stable formal carriers, but only the direct axis is bridged to a
    // caller's runtime argument by the formal-axis wildcard at validation.
    assert!(formal_runtime_witness(&types, field_axis));
    assert!(formal_witness_is_field_axis(&types, field_axis));
    assert!(formal_runtime_witness(&types, direct_axis));
    assert!(!formal_witness_is_field_axis(&types, direct_axis));
    // An aggregate-carried size has no such bridge, so a caller-local origin is
    // never mistaken for the field-axis formal it must be keyed against.
    let local = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(8))));
    assert!(!formal_witness_is_field_axis(&types, local));
}

#[test]
fn monomorphization_runaway_shape_resolution_requires_interned_successor() {
    let mut types = TypeTable::new();
    let parameter = Symbol(70);
    let n = types.intern_index(IndexExpr::Param(parameter));
    let next = types.intern_index(IndexExpr::Affine { base: n, offset: 1 });
    let three = types.intern_index(IndexExpr::Literal(3));
    let mut parent = MirShapeBindings::default();
    parent.insert(parameter, three);

    // Both worklists resolve child shapes through this immutable arena: they
    // cannot manufacture the next literal if it was not already interned.
    assert_eq!(resolve_parent_shape_binding(&types, n, &parent), Some(three));
    assert_eq!(resolve_parent_shape_binding(&types, next, &parent), None);
    let four = types.intern_index(IndexExpr::Literal(4));
    assert_eq!(resolve_parent_shape_binding(&types, next, &parent), Some(four));
    parent.insert(parameter, four);
    assert_eq!(resolve_parent_shape_binding(&types, next, &parent), None);
}

#[test]
fn monomorphization_runaway_local() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::AnalysisStamp;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack("main {}", &pack));
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success());
    let libraries = LibraryRegistry::default();
    let facts = FunctionFactTable::default();
    let uses = ResolvedUseIndex::default();
    let identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display = DisplayTokens::latin();
    let unit = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &facts,
        resolved_uses: &uses,
        qualified_identities: &identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display,
        interner: &parsed.interner,
    };
    for growing in [false, true] {
        let mut types = analysis.types.clone();
        let mut interner = parsed.interner.clone();
        let name = interner.intern("T");
        let param = types.intern(Type::Param(name));
        let child = if growing { types.array(param) } else { param };
        let initial = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let mut concrete = initial;
        if growing {
            for _ in 0..=MAX_MONOMORPHIZATIONS {
                concrete = types.array(concrete);
            }
        }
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
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let template = make_function(1, Some(source), child);
        let root = make_function(0, None, initial);
        let s = Symbol(0);
        let diagnostics = DiagnosticSymbols {
            format_template: s,
            nihil: s,
            lockstep_length_mismatch: s,
            ordo_no_member: s,
            potentia_negative_exponent: s,
            numerus_division_failed: s,
            modulus_division_failed: s,
            numerus_overflow: s,
            negative_shift_count: s,
            range_step_not_positive: s,
            map_changed_size: s,
            ponde_invalid_index: s,
            accipe_invalid_index: s,
            at_out_of_range: s,
            insert_out_of_range: s,
            swap_out_of_range: s,
            slice_out_of_range: s,
            slice_view_out_of_range: s,
            take_out_of_range: s,
            take_last_out_of_range: s,
            drop_out_of_range: s,
            ranged_push_past_maximum: s,
            ranged_remove_below_minimum: s,
            bounded_push_past_capacity: s,
            point_membership_failed: s,
            space_enumeration_budget: s,
            space_axis_duplicate_coordinate: s,
            mapping_small_ordinal_budget: s,
            mapping_inverse_budget: s,
            rounding_hints: [s; 4],
        };
        let mut lowerer = MirLowerer {
            unit,
            shape_obligations: unit.shape_obligations,
            types: &types,
            interner: &interner,
            options: MirLoweringOptions::default(),
            empty_textus: s,
            diagnostics,
            errors: vec![],
            functions: vec![root, template.clone()],
            closure_environments: vec![],
            device_function_metadata: Default::default(),
            carried_ranges: Vec::new(),
            proven_int_ranges: FxHashMap::default(),
            carried_seeds: Default::default(),
            kernel_eligibility_rejections: vec![],
            grid_reduction_launch_bodies: vec![],
            pending_tensor_limes: Arc::new(Mutex::new(vec![])),
            deferred_tensor_limes: vec![],
            pending_sort_directions: Arc::new(Mutex::new(vec![])),
            deferred_sort_directions: vec![],
            pending_tensor_policies: Arc::new(Mutex::new(vec![])),
            deferred_tensor_policies: vec![],
            struct_field_types: None,
            struct_type_params: Default::default(),
        };
        let index = MirFunctionIndex::for_functions(&lowerer.functions);
        let mut state = MonomorphizationState {
            lowerer: &mut lowerer,
            templates: TemplateTables {
                templates: FxHashMap::from_iter([(source, template)]),
                prelaunch_templates: Default::default(),
                generic_param_order: FxHashMap::from_iter([(
                    source,
                    vec![OrderedParam { name, kind: ParamKind::Typus, runtime_witness: None }],
                )]),
            },
            field_types: FieldTypeIndex {
                struct_fields: Arc::new(FxHashMap::default()),
                type_index: ExistingTypeIndex::build(&types),
            },
            contracts: ContractDispatchTables {
                contract_methods: Default::default(),
                genus_methods: Default::default(),
            },
            worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, Some(MirFunctionId(2))),
            function_index: index,
            helper_seed_clones: Vec::new(),
        };
        state.run();
        if growing {
            assert_eq!(state.worklist.published().len(), MAX_MONOMORPHIZATIONS);
            assert_eq!(state.worklist.instance_index_len(), MAX_MONOMORPHIZATIONS);
            assert_eq!(state.lowerer.errors.len(), 1);
            assert_eq!(
                state.lowerer.errors[0].issue,
                "invalid_mir_generic_monomorphization_limit_exceeded_1024"
            );
        } else {
            assert!(state.lowerer.errors.is_empty(), "{:?}", state.lowerer.errors);
            assert_eq!(state.worklist.published().len(), 1);
            let id = state.worklist.published()[0].1;
            let instance = state.lowerer.functions.iter().find(|f| f.id == id).unwrap();
            let MirStatementKind::Call { callee: MirCallee::Function(target), .. } =
                &instance.blocks[0].statements[0].kind
            else {
                panic!("recursive call was not rewritten");
            };
            assert_eq!(*target, id);
        }
    }
}

/// The internal axis-permutation carrier survives the real local specialization
/// path and the local finalization pass unchanged: a template transposing a
/// tensor operand of shape `[N, M]` to a `[M, N]` result with map `[1,0]`,
/// specialized at `N = M = 4` through a tensor argument witness, keeps the map
/// and its operands while the tensor shapes substitute to the concrete `[4, 4]`
/// witness.
#[test]
fn tensor_permute_axis_correspondence_survives_local_specialization() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::AnalysisStamp;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack("main {}", &pack));
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success());
    let libraries = LibraryRegistry::default();
    let facts = FunctionFactTable::default();
    let uses = ResolvedUseIndex::default();
    let identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display = DisplayTokens::latin();
    let unit = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &facts,
        resolved_uses: &uses,
        qualified_identities: &identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display,
        interner: &parsed.interner,
    };

    let mut types = analysis.types.clone();
    let mut interner = parsed.interner.clone();
    let n_name = interner.intern("N");
    let m_name = interner.intern("M");
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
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
    let permute_map = [1usize, 0];
    let permute_operand = MirOperand::Place(MirPlace::local(MirLocalId(0)));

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
                            radix_mir::MirTensorPermute::from_usizes(&permute_map).unwrap(),
                        ),
                        args: vec![permute_operand.clone()],
                        return_ty: MirType::semantic(tensor_mn),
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
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let s = Symbol(0);
    let diagnostics = DiagnosticSymbols {
        format_template: s,
        nihil: s,
        lockstep_length_mismatch: s,
        ordo_no_member: s,
        potentia_negative_exponent: s,
        numerus_division_failed: s,
        modulus_division_failed: s,
        numerus_overflow: s,
        negative_shift_count: s,
        range_step_not_positive: s,
        map_changed_size: s,
        ponde_invalid_index: s,
        accipe_invalid_index: s,
        at_out_of_range: s,
        insert_out_of_range: s,
        swap_out_of_range: s,
        slice_out_of_range: s,
        slice_view_out_of_range: s,
        take_out_of_range: s,
        take_last_out_of_range: s,
        drop_out_of_range: s,
        ranged_push_past_maximum: s,
        ranged_remove_below_minimum: s,
        bounded_push_past_capacity: s,
        point_membership_failed: s,
        space_enumeration_budget: s,
        space_axis_duplicate_coordinate: s,
        mapping_small_ordinal_budget: s,
        mapping_inverse_budget: s,
        rounding_hints: [s; 4],
    };
    let mut lowerer = MirLowerer {
        unit,
        shape_obligations: unit.shape_obligations,
        types: &types,
        interner: &interner,
        options: MirLoweringOptions::default(),
        empty_textus: s,
        diagnostics,
        errors: vec![],
        functions: vec![root, template.clone()],
        closure_environments: vec![],
        device_function_metadata: Default::default(),
        carried_ranges: Vec::new(),
        proven_int_ranges: FxHashMap::default(),
        carried_seeds: Default::default(),
        kernel_eligibility_rejections: vec![],
        grid_reduction_launch_bodies: vec![],
        pending_tensor_limes: Arc::new(Mutex::new(vec![])),
        deferred_tensor_limes: vec![],
        pending_sort_directions: Arc::new(Mutex::new(vec![])),
        deferred_sort_directions: vec![],
        pending_tensor_policies: Arc::new(Mutex::new(vec![])),
        deferred_tensor_policies: vec![],
        struct_field_types: None,
        struct_type_params: Default::default(),
    };
    let index = MirFunctionIndex::for_functions(&lowerer.functions);
    let mut state = MonomorphizationState {
        lowerer: &mut lowerer,
        templates: TemplateTables {
            templates: FxHashMap::from_iter([(source, template)]),
            prelaunch_templates: Default::default(),
            generic_param_order: FxHashMap::from_iter([(
                source,
                vec![
                    OrderedParam { name: n_name, kind: ParamKind::Magnitudo, runtime_witness: None },
                    OrderedParam { name: m_name, kind: ParamKind::Magnitudo, runtime_witness: None },
                ],
            )]),
        },
        field_types: FieldTypeIndex {
            struct_fields: Arc::new(FxHashMap::default()),
            type_index: ExistingTypeIndex::build(&types),
        },
        contracts: ContractDispatchTables { contract_methods: Default::default(), genus_methods: Default::default() },
        worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, Some(MirFunctionId(2))),
        function_index: index,
        helper_seed_clones: Vec::new(),
    };
    state.run();
    assert!(state.lowerer.errors.is_empty(), "{:?}", state.lowerer.errors);
    assert_eq!(state.worklist.published().len(), 1);
    let (key, instance_id) = state.worklist.published()[0].clone();
    let instance = state
        .lowerer
        .functions
        .iter()
        .find(|function| function.id == instance_id)
        .unwrap()
        .clone();

    // Substitution keeps the carrier, its operand, and the `[M, N]` result
    // shape untouched: shape parameters are finalization's substitution.
    let MirStatementKind::RuntimeCall { call, .. } = &instance.blocks[0].statements[0].kind else {
        panic!("instance lost its runtime call");
    };
    let MirIntrinsic::TensorPermute(payload) = &call.intrinsic else {
        panic!("instance intrinsic is not TensorPermute");
    };
    assert_eq!(payload.as_slice(), &[1u8, 0], "specialization keeps the map");
    assert_eq!(
        call.args,
        vec![permute_operand.clone()],
        "substitution keeps the tensor operand"
    );
    assert!(
        radix_mir::type_contains_param(&types, call.return_ty.semantic_id()),
        "unsubstituted shape parameters survive until finalization"
    );

    // The separate local finalization pass runs with the published key's
    // bindings, exactly as `finalize_monomorphized_shapes` drives it.
    let shape_params = vec![
        OrderedParam { name: n_name, kind: ParamKind::Magnitudo, runtime_witness: None },
        OrderedParam { name: m_name, kind: ParamKind::Magnitudo, runtime_witness: None },
    ];
    let type_bindings = type_bindings_for_key(&shape_params, &key.type_args);
    let shape_bindings = shape_bindings_for_key(&shape_params, &key.shape_args);
    let policy_bindings = policy_bindings_for_key(&shape_params, &key.policy_args);
    let mut finalized = instance.clone();
    let mut errors = Vec::new();
    let index_for_finalize = ExistingTypeIndex::build(&types);
    finalize_instance_function(
        &mut types,
        &mut finalized,
        &type_bindings,
        &shape_bindings,
        &policy_bindings,
        &index_for_finalize,
        &mut errors,
    );
    assert!(errors.is_empty(), "{errors:?}");
    let MirStatementKind::RuntimeCall { call, .. } = &finalized.blocks[0].statements[0].kind else {
        panic!("finalized instance lost its runtime call");
    };
    let MirIntrinsic::TensorPermute(payload) = &call.intrinsic else {
        panic!("finalized intrinsic is not TensorPermute");
    };
    assert_eq!(payload.as_slice(), &[1u8, 0], "finalization keeps the map");
    assert_eq!(call.args, vec![permute_operand], "finalization keeps the tensor operand");
    let Type::Tensor(element, shape) = types.get(call.return_ty.semantic_id()) else {
        panic!("finalized result type is not a tensor");
    };
    assert_eq!(*element, i32_ty, "finalized element type is the concrete witness");
    assert_eq!(
        types.get_index(*shape),
        &IndexExpr::Tuple(vec![four, four]),
        "finalized `[M, N]` result resolves to the `[4, 4]` witness"
    );
    let Type::Tensor(_, parameter_shape) = types.get(finalized.params[0].ty.semantic_id()) else {
        panic!("finalized parameter type is not a tensor");
    };
    assert_eq!(
        types.get_index(*parameter_shape),
        &IndexExpr::Tuple(vec![four, four]),
        "finalized `[N, M]` parameter resolves to the `[4, 4]` witness"
    );
    let Type::Tensor(_, local_shape) = types.get(finalized.locals[0].ty.semantic_id()) else {
        panic!("finalized local type is not a tensor");
    };
    assert_eq!(
        types.get_index(*local_shape),
        &IndexExpr::Tuple(vec![four, four]),
        "finalized `[N, M]` local storage resolves to the `[4, 4]` witness"
    );
}

#[test]
fn helper_clone_inherits_its_source_carrier_seeds() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::AnalysisStamp;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack("main {}", &pack));
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success());
    let libraries = LibraryRegistry::default();
    let facts = FunctionFactTable::default();
    let uses = ResolvedUseIndex::default();
    let identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display = DisplayTokens::latin();
    let unit = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &facts,
        resolved_uses: &uses,
        qualified_identities: &identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display,
        interner: &parsed.interner,
    };

    let mut types = analysis.types.clone();
    let mut interner = parsed.interner.clone();
    let type_name = interner.intern("T");
    let param_ty = types.intern(Type::Param(type_name));
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let span = Span::default();
    let source = DefId(88);
    let wide_value = MirValueId(7);

    // A source-less, parameter-bearing helper whose single multiplication analysis flagged.
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: MirType::semantic(param_ty),
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocalDecl {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(param_ty),
            mutable: false,
            span,
        }],
        temps: vec![MirTemp { id: MirTempId(0), ty: MirType::semantic(i32_ty), span }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: wide_value,
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(3)),
                        },
                        ty: MirType::semantic(i32_ty),
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))), span },
        }],
        return_ty: MirType::semantic(i32_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // A generic template that calls the helper, so specialization clones it under a fresh ID.
    let template = MirFunction {
        id: MirFunctionId(2),
        source: Some(source),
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
                    callee: MirCallee::Function(helper.id),
                    args: vec![MirOperand::Constant(MirConstant::Int(2))],
                },
                span,
            }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let s = Symbol(0);
    let diagnostics = DiagnosticSymbols {
        format_template: s,
        nihil: s,
        lockstep_length_mismatch: s,
        ordo_no_member: s,
        potentia_negative_exponent: s,
        numerus_division_failed: s,
        modulus_division_failed: s,
        numerus_overflow: s,
        negative_shift_count: s,
        range_step_not_positive: s,
        map_changed_size: s,
        ponde_invalid_index: s,
        accipe_invalid_index: s,
        at_out_of_range: s,
        insert_out_of_range: s,
        swap_out_of_range: s,
        slice_out_of_range: s,
        slice_view_out_of_range: s,
        take_out_of_range: s,
        take_last_out_of_range: s,
        drop_out_of_range: s,
        ranged_push_past_maximum: s,
        ranged_remove_below_minimum: s,
        bounded_push_past_capacity: s,
        point_membership_failed: s,
        space_enumeration_budget: s,
        space_axis_duplicate_coordinate: s,
        mapping_small_ordinal_budget: s,
        mapping_inverse_budget: s,
        rounding_hints: [s; 4],
    };

    let mut lowerer = MirLowerer {
        unit,
        shape_obligations: unit.shape_obligations,
        types: &types,
        interner: &interner,
        options: MirLoweringOptions::default(),
        empty_textus: s,
        diagnostics,
        errors: vec![],
        functions: vec![helper.clone(), template.clone()],
        closure_environments: vec![],
        device_function_metadata: Default::default(),
        carried_ranges: Vec::new(),
        proven_int_ranges: FxHashMap::default(),
        carried_seeds: FxHashMap::from_iter([(
            source,
            FxHashMap::from_iter([(helper.id, FxHashSet::from_iter([wide_value]))]),
        )]),
        kernel_eligibility_rejections: vec![],
        grid_reduction_launch_bodies: vec![],
        pending_tensor_limes: Arc::new(Mutex::new(vec![])),
        deferred_tensor_limes: vec![],
        pending_sort_directions: Arc::new(Mutex::new(vec![])),
        deferred_sort_directions: vec![],
        pending_tensor_policies: Arc::new(Mutex::new(vec![])),
        deferred_tensor_policies: vec![],
        struct_field_types: None,
        struct_type_params: Default::default(),
    };
    let index = MirFunctionIndex::for_functions(&lowerer.functions);
    let mut state = MonomorphizationState {
        lowerer: &mut lowerer,
        templates: TemplateTables {
            templates: FxHashMap::from_iter([(source, template.clone())]),
            prelaunch_templates: Default::default(),
            generic_param_order: FxHashMap::from_iter([(
                source,
                vec![OrderedParam { name: type_name, kind: ParamKind::Typus, runtime_witness: None }],
            )]),
        },
        field_types: FieldTypeIndex {
            struct_fields: Arc::new(FxHashMap::default()),
            type_index: ExistingTypeIndex::build(&types),
        },
        contracts: ContractDispatchTables { contract_methods: Default::default(), genus_methods: Default::default() },
        worklist: SpecializationWorklist::new(MAX_MONOMORPHIZATIONS, Some(MirFunctionId(3))),
        function_index: index,
        helper_seed_clones: Vec::new(),
    };
    let key = MirMonomorphizationKey {
        source,
        type_args: vec![MirType::semantic(i32_ty)],
        shape_args: vec![],
        policy_args: vec![],
    };
    let caller_id = state
        .ensure_instance(&template, &key, span)
        .expect("helper specialization");
    assert!(state.lowerer.errors.is_empty(), "{:?}", state.lowerer.errors);

    let [(helper_id, clone_id)] = state.helper_seed_clones[..] else {
        panic!("expected one helper clone: {:?}", state.helper_seed_clones);
    };
    assert_eq!(helper_id, helper.id);
    assert_ne!(clone_id, helper.id, "the clone must take a fresh function ID");

    let mut seeds: FxHashMap<_, _> = std::mem::take(&mut state.lowerer.carried_seeds)
        .into_values()
        .flatten()
        .collect();
    let mut program = MirProgram { functions: std::mem::take(&mut state.lowerer.functions) };
    let mut carrier_types = types.clone();
    // Without the transfer the clone is absent from the seed map, so its multiplication stays
    // narrow and no checked store appears: the defect the copy repairs.
    let mut untransferred = program.clone();
    carriers::carry_flagged_intermediates(&seeds, &mut carrier_types, &mut untransferred);
    let untransferred_clone = untransferred
        .functions
        .iter()
        .find(|f| f.id == clone_id)
        .expect("clone committed");
    assert!(
        untransferred_clone
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if value.id == wide_value
                        && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                        && value.ty.semantic_id() == i32_ty
            )),
        "without the seed copy the clone keeps narrow arithmetic"
    );
    assert!(
        !untransferred_clone.blocks.iter().flat_map(|b| &b.statements).any(|statement| matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(conversion) if conversion.store.is_some())
        )),
        "without the seed copy the clone omits the checked narrowing"
    );
    // The defect is observable where it matters: composing the clone into the specialized
    // caller splices the narrow multiplication and no checked narrowing into that body.
    let mut untransferred_composed = untransferred;
    compose_with_helper_clone(
        &mut untransferred_composed,
        &carrier_types,
        &interner,
        source,
        clone_id,
        caller_id,
    );
    assert_composed_caller_arithmetic(&untransferred_composed, caller_id, &carrier_types, false);
    crate::lower::copy_helper_seed_clones(&mut seeds, &state.helper_seed_clones);
    carriers::carry_flagged_intermediates(&seeds, &mut carrier_types, &mut program);
    let clone = program
        .functions
        .iter()
        .find(|f| f.id == clone_id)
        .expect("clone committed");
    assert!(
        clone
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|statement| match &statement.kind {
                MirStatementKind::Assign { value, .. } =>
                    value.id == wide_value
                        && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                        && matches!(
                            carrier_types.get(value.ty.semantic_id()),
                            Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                        ),
                _ => false,
            }),
        "the clone's flagged multiplication must take the carrier"
    );
    assert!(
        clone
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(conversion)
                        if conversion.store.is_some()
                            && matches!(
                                carrier_types.get(conversion.source_ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                            ))
            )),
        "the clone must narrow the carried value with a checked store"
    );
    // Composition splices the carried clone body into the caller, so the caller itself must hold
    // the widened multiplication and the checked narrowing that confines it.
    compose_with_helper_clone(&mut program, &carrier_types, &interner, source, clone_id, caller_id);
    assert_composed_caller_arithmetic(&program, caller_id, &carrier_types, true);
}

/// Compose the caller's device call to `clone` using the production composition entry point, with
/// the caller as a kernel entry and the source-less clone as a device fragment.
fn compose_with_helper_clone(
    program: &mut MirProgram,
    types: &TypeTable,
    interner: &Interner,
    source: DefId,
    clone: MirFunctionId,
    caller: MirFunctionId,
) {
    let roles = FxHashMap::from_iter([(source, MirDeviceRole::Kernel)]);
    let metadata: MirDeviceFunctionMetadataMap = FxHashMap::from_iter([(
        clone,
        MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity { parent: caller, ordinal: 0 },
            role: MirDeviceRole::Fragment,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Private,
            origin: MirFunctionOrigin::KernelCallBody,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            group_outer_axes: None,
            refused_backends: radix_mir::device::MirRefusedBackends::default(),
            width_refusal: None,
            tier: radix_mir::device::KernelTier::Default,
            prelaunch: None,
            symbol_suffix: None,
            hidden_size_start: None,
        },
    )]);
    let errors = crate::fragment_composition::compose_keeping_template_callees(
        &mut program.functions,
        &[],
        &roles,
        &metadata,
        crate::fragment_composition::active_budget(),
        Some(interner),
        &FxHashSet::default(),
        &[],
        Some(types),
    );
    assert!(errors.is_empty(), "composition failed: {errors:?}");
}

/// Assert the composed caller holds the helper's multiplication at the carried (or narrow) width,
/// and only a carried computation adds the checked narrowing store.
fn assert_composed_caller_arithmetic(program: &MirProgram, caller: MirFunctionId, types: &TypeTable, carried: bool) {
    let caller = program
        .functions
        .iter()
        .find(|function| function.id == caller)
        .expect("composed caller committed");
    let width = if carried { NumericWidth::I64 } else { NumericWidth::I32 };
    assert!(
        caller
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                        && matches!(
                            types.get(value.ty.semantic_id()),
                            Type::SizedNumeric(Primitive::Int, found) if *found == width
                        )
            )),
        "the composed caller must hold the {width:?} multiplication"
    );
    let narrowed = caller
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, radix_mir::MirIntrinsic::Convert(conversion)
                        if conversion.store.is_some()
                            && matches!(
                                types.get(conversion.source_ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Int, found) if *found == width
                            ))
            )
        });
    assert_eq!(
        narrowed, carried,
        "the composed caller's checked narrowing must follow the carried computation"
    );
}
