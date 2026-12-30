use super::*;

#[test]
fn sibling_space_metadata_rehomes_distinct_definitions_and_refinements() {
    use radix_types::{
        SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr,
    };
    let mut source_interner = Interner::new();
    let axis_name = source_interner.intern("axis");
    let text = source_interner.intern("hello");
    let mut source = TypeTable::new();
    let extent = source.intern_index(IndexExpr::Literal(1));
    let domain = SpaceDomainSpec {
        space_def_id: DefId(4100),
        type_param_names: vec![],
        axes: vec![SpaceAxisSpec {
            def_id: DefId(4101),
            origin: None,
            name: axis_name,
            order: 0,
            ty: source.primitive(Primitive::String),
            domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Text(text)]),
            extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    source.register_space_domain(DefId(4100), domain);
    source.register_space_refinement(
        (7, 9),
        SpacePredicateExpr::Value(SpaceAxisValue::Text(text)),
    );
    let mut target = TypeTable::new();
    let mut target_interner = Interner::new();
    target_interner.intern("unrelated");
    let mut next = 2_000_001_000;
    let variants = HashMap::new();
    let symbols = HashMap::new();
    let first_spans = rehome_space_refinement_spans(&source, &target);
    rehome_space_metadata(
        &source,
        &mut target,
        &source_interner,
        &mut target_interner,
        &[],
        &HashMap::from([(DefId(4100), DefId(9001))]),
        &variants,
        &symbols,
        &symbols,
        &first_spans,
        &mut next,
    )
    .unwrap();
    let second_spans = rehome_space_refinement_spans(&source, &target);
    rehome_space_metadata(
        &source,
        &mut target,
        &source_interner,
        &mut target_interner,
        &[],
        &HashMap::from([(DefId(4100), DefId(9002))]),
        &variants,
        &symbols,
        &symbols,
        &second_spans,
        &mut next,
    )
    .unwrap();
    assert_ne!(first_spans[&(7, 9)], second_spans[&(7, 9)]);
    let first = target.space_domain(DefId(9001)).unwrap();
    let second = target.space_domain(DefId(9002)).unwrap();
    assert_ne!(first.axes[0].def_id, second.axes[0].def_id);
    assert_eq!(target_interner.resolve(first.axes[0].name), "axis");
    assert_eq!(
        first.axes[0].domain,
        SpaceAxisDomain::Values(vec![SpaceAxisValue::Text(
            target_interner.lookup("hello").unwrap()
        )])
    );
    assert_eq!(
        target.space_refinement(first_spans[&(7, 9)]),
        target.space_refinement(second_spans[&(7, 9)])
    );
    let mut type_only = TypeTable::new();
    type_only.point(radix_types::SpaceRef::Refine {
        base: Box::new(radix_types::SpaceRef::Named(DefId(4100))),
        span: (7, 9),
    });
    let type_only_spans = rehome_space_refinement_spans(&type_only, &target);
    assert_ne!(type_only_spans[&(7, 9)], first_spans[&(7, 9)]);
    assert_ne!(type_only_spans[&(7, 9)], second_spans[&(7, 9)]);
}

#[test]
fn remapped_validation_preserves_complete_owner_field_order() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let partial_ty = MirType::semantic(types.primitive(Primitive::String));
    let mut interner = Interner::new();
    let hidden = interner.intern("hidden");
    let visible = interner.intern("visible");
    let def = DefId(4000);
    let mut partial = RemappedValidation::default();
    partial.struct_field_order.insert(def, vec![visible]);
    partial
        .struct_fields
        .insert(def, HashMap::from([(visible, partial_ty)]));
    let mut owner = RemappedValidation::default();
    owner.struct_field_order.insert(def, vec![hidden, visible]);
    owner
        .struct_fields
        .insert(def, HashMap::from([(hidden, ty), (visible, ty)]));

    for (first, second) in [(&partial, &owner), (&owner, &partial)] {
        let mut merged = RemappedValidation::default();
        merged.merge(first);
        merged.merge(second);
        assert_eq!(merged.struct_field_order[&def], [hidden, visible]);
        assert_eq!(merged.struct_fields[&def].len(), 2);
        assert_eq!(merged.struct_fields[&def][&visible], ty);

        let mut context = radix_mir::MirValidationContext::new(&types);
        first.apply(&mut context);
        second.apply(&mut context);
        assert_eq!(context.struct_field_order[&def], [hidden, visible]);
        assert_eq!(context.struct_fields[&def].len(), 2);
        assert_eq!(context.struct_fields[&def][&visible], ty);
    }
}

#[test]
fn remapped_validation_keeps_colliding_struct_and_variant_consumers() {
    // This is the source shape from parameter.fab: the same source DefId
    // reaches both metadata domains because variant lowering falls back to
    // a bare name lookup when its parent-qualified entry is unavailable.
    let source_def = DefId(4109);
    let source_enum = DefId(4110);
    let struct_dest = DefId(2_000_000_301);
    let enum_dest = DefId(2_000_000_302);
    let variant_dest = DefId(2_000_000_235);

    let source_types = TypeTable::new();
    let number = source_types.primitive(Primitive::Int);
    let mut source = radix_mir::MirValidationContext::new(&source_types);
    let mut source_interner = Interner::new();
    let struct_field = source_interner.intern("struct_field");
    let variant_field = source_interner.intern("variant_field");
    source
        .struct_fields
        .entry(source_def)
        .or_default()
        .insert(struct_field, MirType::semantic(number));
    source.variant_parents.insert(source_def, source_enum);
    source.enum_variants.insert(source_enum, vec![source_def]);
    source
        .variant_fields
        .entry(source_def)
        .or_default()
        .insert(variant_field, MirType::semantic(number));

    let mut struct_remap = HashMap::new();
    struct_remap.insert(source_def, struct_dest);
    struct_remap.insert(source_enum, enum_dest);
    let mut variant_remap = HashMap::new();
    variant_remap.insert(source_def, variant_dest);
    let mut entry_interner = Interner::new();
    let source_rewrites = SourceRewrites::new();
    let remapped = collect_remapped_validation(
        &source,
        &source_interner,
        &mut entry_interner,
        &[],
        &struct_remap,
        &variant_remap,
        &HashMap::new(),
        &source_types,
        &source_rewrites,
        Path::new("parameter.fab"),
    )
    .expect("all source definitions are remapped");

    // Struct consumers must keep the struct slot, while variant consumers
    // must keep the package-synthetic variant slot. A precedence-based
    // lookup cannot satisfy both assertions for one source DefId.
    assert!(remapped.struct_fields.contains_key(&struct_dest));
    assert!(!remapped.struct_fields.contains_key(&variant_dest));
    assert_eq!(
        remapped.variant_parents.get(&variant_dest),
        Some(&enum_dest)
    );
    assert_eq!(
        remapped.enum_variants.get(&enum_dest),
        Some(&vec![variant_dest])
    );
    assert!(remapped.variant_fields.contains_key(&variant_dest));
    assert!(!remapped.variant_fields.contains_key(&struct_dest));
}

#[test]
fn struct_metadata_follows_its_owner_through_overlapping_package_ids() {
    // A fieldless imported struct lands on the old local ID of a populated
    // struct. Its empty order is a subsequence of every declaration order.
    let types = TypeTable::new();
    let mut context = radix_mir::MirValidationContext::new(&types);
    let empty = DefId(4100);
    let populated = DefId(4110);
    let destination = DefId(4120);
    let required = Symbol(10);
    let optional = Symbol(11);
    let ty = MirType::semantic(types.primitive(Primitive::String));
    context.struct_fields.entry(empty).or_default();
    context.struct_field_order.insert(empty, vec![]);
    context
        .struct_fields
        .entry(populated)
        .or_default()
        .extend([(required, ty), (optional, ty)]);
    context
        .struct_field_order
        .insert(populated, vec![required, optional]);
    context
        .optional_struct_fields
        .entry(populated)
        .or_default()
        .insert(optional);
    context
        .nullable_struct_fields
        .entry(populated)
        .or_default()
        .insert(optional);
    context
        .mutable_struct_fields
        .entry(populated)
        .or_default()
        .insert(required);
    context
        .json_struct_field_keys
        .entry(populated)
        .or_default()
        .insert(required, "key".into());
    let remap = HashMap::from([(empty, populated), (populated, destination)]);
    rewrite_validation_def_ids(&mut context, &HashMap::new(), &remap);
    let mut supplement = RemappedValidation::default();
    supplement.struct_fields.entry(populated).or_default();
    supplement.struct_field_order.insert(populated, vec![]);
    supplement.apply(&mut context);

    assert!(context.struct_fields[&populated].is_empty());
    assert!(context.struct_field_order[&populated].is_empty());
    assert!(!context.struct_fields.contains_key(&empty));
    assert_eq!(
        context.struct_field_order[&destination],
        [required, optional]
    );
    assert_eq!(context.struct_fields[&destination][&required], ty);
    for (rows, field) in [
        (&context.optional_struct_fields, optional),
        (&context.nullable_struct_fields, optional),
        (&context.mutable_struct_fields, required),
    ] {
        assert!(!rows.contains_key(&populated));
        assert!(rows[&destination].contains(&field));
    }
    assert!(!context.json_struct_field_keys.contains_key(&populated));
    assert_eq!(
        context.json_struct_field_keys[&destination][&required],
        "key"
    );
}

#[test]
fn rewrite_validation_def_ids_moves_source_local_fields_off_remapped_dests() {
    // dtype.fab after remap: DType.I32 dest is 4116 (empty payload), while
    // source-local DTypeError.UnknownName still occupies DefId 4116 with
    // commune `message`. Applying remapped metadata without moving keys
    // contaminates the unit-variant slot.
    let i32_source = DefId(4100);
    let unknown_name_source = DefId(4116);
    let i32_dest = DefId(4116);
    let unknown_name_dest = DefId(4119);
    let dtype = DefId(4096);
    let dtype_error = DefId(4115);
    let dtype_dest = DefId(4112);
    let dtype_error_dest = DefId(4118);

    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let mut context = radix_mir::MirValidationContext::new(&types);
    let mut interner = Interner::new();
    let message = interner.intern("message");
    context.variant_fields.entry(i32_source).or_default();
    context
        .variant_fields
        .entry(unknown_name_source)
        .or_default()
        .insert(message, MirType::semantic(text));
    context.variant_parents.insert(i32_source, dtype);
    context
        .variant_parents
        .insert(unknown_name_source, dtype_error);
    context.enum_variants.insert(dtype, vec![i32_source]);
    context
        .enum_variants
        .insert(dtype_error, vec![unknown_name_source]);

    let mut variant_remap = HashMap::new();
    variant_remap.insert(i32_source, i32_dest);
    variant_remap.insert(unknown_name_source, unknown_name_dest);
    let mut struct_remap = HashMap::new();
    struct_remap.insert(dtype, dtype_dest);
    struct_remap.insert(dtype_error, dtype_error_dest);

    rewrite_validation_def_ids(&mut context, &variant_remap, &struct_remap);

    let i32_fields = context
        .variant_fields
        .get(&i32_dest)
        .expect("remapped DType.I32 keeps a field slot");
    assert!(
        !i32_fields.contains_key(&message),
        "commune message must not remain on the remapped unit-variant dest"
    );
    assert_eq!(
        context
            .variant_fields
            .get(&unknown_name_dest)
            .map(|fields| fields.contains_key(&message)),
        Some(true),
        "DTypeError.UnknownName must keep message at its remapped dest"
    );
    assert_eq!(context.variant_parents.get(&i32_dest), Some(&dtype_dest));
    assert_eq!(
        context.variant_parents.get(&unknown_name_dest),
        Some(&dtype_error_dest)
    );
}

#[test]
fn rewrite_lowered_type_ids_applies_remapped_validation_off_rewritten_keys() {
    // Full production path for dtype.fab: the sibling unit's context goes
    // through rewrite_lowered_type_ids, which must move source-local keys
    // BEFORE remapped.apply. Source-local DTypeError.UnknownName still
    // occupies DefId 4116 with commune `message`, and the consumer's
    // DType.I32 remaps onto 4116; apply runs or_insert, so unrewritten
    // keys leave message on the unit-variant slot.
    let i32_source = DefId(4100);
    let unknown_name_source = DefId(4116);
    let i32_dest = DefId(4116);
    let unknown_name_dest = DefId(4119);
    let dtype = DefId(4096);
    let dtype_error = DefId(4115);
    let dtype_dest = DefId(4112);
    let dtype_error_dest = DefId(4118);

    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let mut source = radix_mir::MirValidationContext::new(&types);
    let mut interner = Interner::new();
    let message = interner.intern("message");
    source.variant_fields.entry(i32_source).or_default();
    source
        .variant_fields
        .entry(unknown_name_source)
        .or_default()
        .insert(message, MirType::semantic(text));
    source.variant_parents.insert(i32_source, dtype);
    source
        .variant_parents
        .insert(unknown_name_source, dtype_error);
    source.enum_variants.insert(dtype, vec![i32_source]);
    source
        .enum_variants
        .insert(dtype_error, vec![unknown_name_source]);

    let validated = radix_mir::ValidatedMir::new(MirProgram::new(), source.clone())
        .expect("sibling dtype unit validates before the rewrite");
    let lowered = LoweredMirUnit {
        interner: Interner::new(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    };

    let mut variant_remap = HashMap::new();
    variant_remap.insert(i32_source, i32_dest);
    variant_remap.insert(unknown_name_source, unknown_name_dest);
    let mut struct_remap = HashMap::new();
    struct_remap.insert(dtype, dtype_dest);
    struct_remap.insert(dtype_error, dtype_error_dest);

    let mut entry_interner = Interner::new();
    let remapped = collect_remapped_validation(
        &source,
        &interner,
        &mut entry_interner,
        &[],
        &struct_remap,
        &variant_remap,
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("dtype.fab"),
    )
    .expect("all source definitions are remapped");

    let rewritten = rewrite_lowered_type_ids(
        lowered,
        &[],
        &types,
        &variant_remap,
        &struct_remap,
        &remapped,
        Path::new("dtype.fab"),
    )
    .expect("rewrite + remapped.apply must revalidate the sibling unit");

    let validation = rewritten.validated.validation();
    let i32_fields = validation
        .variant_fields
        .get(&i32_dest)
        .expect("remapped DType.I32 keeps a field slot");
    assert!(
        !i32_fields.contains_key(&message),
        "commune message must not land on the remapped unit-variant dest through rewrite + apply"
    );
    assert_eq!(
        validation
            .variant_fields
            .get(&unknown_name_dest)
            .map(|fields| fields.contains_key(&message)),
        Some(true),
        "DTypeError.UnknownName must keep message at its remapped dest"
    );
    assert_eq!(validation.variant_parents.get(&i32_dest), Some(&dtype_dest));
    assert_eq!(
        validation.variant_parents.get(&unknown_name_dest),
        Some(&dtype_error_dest)
    );
}

// ── Package-link id plumbing over option chains, switch cases, closures and
//    tensor-edge identities: pure rewrites with observable id effects ──

pub(super) fn fn_const(id: u32) -> MirOperand {
    MirOperand::Constant(MirConstant::Function(MirFunctionId(id)))
}

fn variant_place(variant: u32, symbol: Symbol) -> MirOperand {
    let mut place = MirPlace::local(radix_mir::MirLocalId(0));
    place.projections.push(MirProjection::VariantField {
        variant: DefId(variant),
        field: symbol,
    });
    MirOperand::Place(place)
}

pub(super) fn closure_callee(function: u32, environment: u32, captured: u32) -> MirClosureCallee {
    MirClosureCallee {
        function: MirFunctionId(function),
        environment: fn_const(captured),
        environment_id: MirClosureEnvironmentId(environment),
    }
}

#[test]
fn tensor_edge_identity_rewrite_follows_nominals_through_every_wrapper() {
    use radix_mir_lower::lower::{
        MirTensorEdgeAppliedArg as Arg, MirTensorEdgeShapeIdentity as Shape,
        MirTensorEdgeTypeIdentity as Identity,
    };
    let rewrites: HashMap<DefId, DefId> = [(DefId(1), DefId(101)), (DefId(2), DefId(102))].into();
    let leaf = |def| Box::new(Identity::Struct(DefId(def)));
    let mut identity = Identity::Tuple(vec![
        Identity::Applied(
            leaf(1),
            vec![
                Arg::Type(Identity::Enum(DefId(2))),
                Arg::Size(Shape::Literal(4)),
            ],
        ),
        Identity::Union(vec![Identity::Interface(DefId(1))]),
        Identity::Intersection(vec![Identity::Option(leaf(2))]),
        Identity::Record(vec![("f".to_owned(), Identity::Array(leaf(1)))]),
        Identity::Tensor(leaf(2), Shape::Literal(3)),
        Identity::Ref(radix_types::SemanticMutability::Mutable, leaf(1)),
        // Not in the rewrite map: the identity is kept as is.
        Identity::Struct(DefId(9)),
        Identity::Primitive(Primitive::Int),
    ]);
    rewrite_tensor_edge_type_identity(&mut identity, &rewrites);
    assert_eq!(
        identity,
        Identity::Tuple(vec![
            Identity::Applied(
                leaf(101),
                vec![
                    Arg::Type(Identity::Enum(DefId(102))),
                    Arg::Size(Shape::Literal(4)),
                ],
            ),
            Identity::Union(vec![Identity::Interface(DefId(101))]),
            Identity::Intersection(vec![Identity::Option(leaf(102))]),
            Identity::Record(vec![("f".to_owned(), Identity::Array(leaf(101)))]),
            Identity::Tensor(leaf(102), Shape::Literal(3)),
            Identity::Ref(radix_types::SemanticMutability::Mutable, leaf(101)),
            Identity::Struct(DefId(9)),
            Identity::Primitive(Primitive::Int),
        ])
    );
}

#[test]
fn option_chain_variant_rewrite_reaches_links_and_operands() {
    let mut interner = Interner::new();
    let field = interner.intern("field");
    let remap: HashMap<DefId, DefId> = [(DefId(1), DefId(11)), (DefId(2), DefId(12))].into();

    let mut link = MirOptionChainLink::VariantField {
        variant: DefId(1),
        field,
    };
    rewrite_option_chain_variant_defs(&mut link, &remap);
    assert!(matches!(
        link,
        MirOptionChainLink::VariantField {
            variant: DefId(11),
            ..
        }
    ));
    // An unmapped variant is left alone.
    let mut link = MirOptionChainLink::VariantField {
        variant: DefId(7),
        field,
    };
    rewrite_option_chain_variant_defs(&mut link, &remap);
    assert!(matches!(
        link,
        MirOptionChainLink::VariantField {
            variant: DefId(7),
            ..
        }
    ));

    let mut link = MirOptionChainLink::Index(variant_place(2, field));
    rewrite_option_chain_variant_defs(&mut link, &remap);
    assert_eq!(link, MirOptionChainLink::Index(variant_place(12, field)));

    let mut link = MirOptionChainLink::Call {
        callee: MirCallee::Function(MirFunctionId(0)),
        args: vec![variant_place(1, field), variant_place(2, field)],
    };
    rewrite_option_chain_variant_defs(&mut link, &remap);
    assert_eq!(
        link,
        MirOptionChainLink::Call {
            callee: MirCallee::Function(MirFunctionId(0)),
            args: vec![variant_place(11, field), variant_place(12, field)],
        }
    );

    let mut link = MirOptionChainLink::Field(field);
    rewrite_option_chain_variant_defs(&mut link, &remap);
    assert_eq!(link, MirOptionChainLink::Field(field));

    // Through the option op: base operand and link are both rewritten.
    let mut op = MirOptionOp::Chain {
        base: variant_place(1, field),
        link: MirOptionChainLink::VariantField {
            variant: DefId(2),
            field,
        },
    };
    rewrite_option_variant_defs(&mut op, &remap);
    match op {
        MirOptionOp::Chain { base, link } => {
            assert_eq!(base, variant_place(11, field));
            assert!(matches!(
                link,
                MirOptionChainLink::VariantField {
                    variant: DefId(12),
                    ..
                }
            ));
        }
        other => panic!("expected a chain, got {other:?}"),
    }
}

#[test]
fn function_id_shift_moves_option_chain_calls_switch_cases_and_closures() {
    let mut case = MirSwitchCase {
        value: MirConstant::Function(MirFunctionId(3)),
        target: MirBlockId(1),
    };
    shift_switch_case_ids(&mut case, 10);
    assert_eq!(case.value, MirConstant::Function(MirFunctionId(13)));
    assert_eq!(case.target, MirBlockId(1));

    let mut link = MirOptionChainLink::Call {
        callee: MirCallee::Closure(closure_callee(1, 2, 3)),
        args: vec![fn_const(4)],
    };
    shift_option_chain_link_ids(&mut link, 10);
    assert_eq!(
        link,
        MirOptionChainLink::Call {
            callee: MirCallee::Closure(closure_callee(11, 12, 13)),
            args: vec![fn_const(14)],
        }
    );
    let mut link = MirOptionChainLink::Index(fn_const(5));
    shift_option_chain_link_ids(&mut link, 10);
    assert_eq!(link, MirOptionChainLink::Index(fn_const(15)));

    let mut op = MirOptionOp::Chain {
        base: fn_const(6),
        link: MirOptionChainLink::Index(fn_const(7)),
    };
    shift_option_ids(&mut op, 100);
    assert_eq!(
        op,
        MirOptionOp::Chain {
            base: fn_const(106),
            link: MirOptionChainLink::Index(fn_const(107))
        }
    );

    let mut closure = closure_callee(1, 2, 3);
    shift_closure_callee_ids(&mut closure, 5);
    assert_eq!(closure, closure_callee(6, 7, 8));
}

// ── Const data member initializer transplant across analyses ──

#[test]
fn linked_aggregate_metadata_rejects_missing_entries() {
    let types = TypeTable::new();
    let mut context = radix_mir::MirValidationContext::new(&types);
    let def = DefId(4801);
    let variant = DefId(4802);
    let parent = DefId(4803);
    let ty = MirType::semantic(types.primitive(Primitive::Void));
    let make_statement = |kind| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(radix_mir::MirLocalId(0)),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(vec![]),
            },
        },
        span: Default::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    make_statement(MirAggregateKind::Struct(def)),
                    make_statement(MirAggregateKind::EnumVariant(variant)),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Default::default(),
                },
                span: Default::default(),
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Default::default(),
        }],
    };
    let check = |context: &radix_mir::MirValidationContext<'_>| {
        validate_linked_metadata(&program, &[], context, Path::new("linked.fab"))
    };
    let error = check(&context).unwrap_err();
    assert!(
        error[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4801"))
    );
    assert!(
        error[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "struct_fields"))
    );
    context.struct_fields.insert(def, Default::default());
    context.struct_field_order.insert(def, vec![]);
    let error = check(&context).unwrap_err();
    assert!(
        error[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4802"))
    );
    assert!(
        error[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "variant_parents"))
    );
    context.variant_parents.insert(variant, parent);
    context.enum_variants.insert(parent, vec![variant]);
    context.variant_fields.insert(variant, Default::default());
    context.variant_field_order.insert(variant, vec![]);
    assert!(check(&context).is_ok());
}

#[test]
fn rebuild_merged_validated_rejects_missing_struct_order() {
    let mut types = TypeTable::new();
    let def = DefId(4901);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(def)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![radix_mir::MirLocal {
                id: radix_mir::MirLocalId(0),
                ty: struct_ty,
                name: None,
                mutable: false,
                span: Default::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(radix_mir::MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Struct(def),
                            ty: struct_ty,
                            fields: MirAggregateFields::Named(vec![]),
                        },
                    },
                    span: Default::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Default::default(),
                },
                span: Default::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Default::default(),
        }],
    };
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.struct_fields.insert(def, Default::default());
    let validated = radix_mir::ValidatedMir::new(program, context)
        .expect("ordinary MIR validation permits absent struct order");
    let lowered = LoweredMirUnit {
        interner: Interner::new(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    };
    let errors =
        match rebuild_merged_validated(lowered, Path::new("linked.fab"), None, &HashMap::new()) {
            Ok(_) => panic!("link must reject absent order"),
            Err(errors) => errors,
        };
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4901"))
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "struct_field_order"))
    );
}

#[test]
fn rebuild_merged_validated_accepts_arena_builtin_nominal() {
    // Compiler-owned builtins are interned in the linked type arena but carry no user
    // declaration schema, so the boundary must not require companion metadata for them.
    let mut types = TypeTable::new();
    let builtin = DefId(1);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(builtin)));
    let locals = vec![radix_mir::MirLocal {
        id: radix_mir::MirLocalId(0),
        ty: struct_ty,
        name: None,
        mutable: false,
        span: Default::default(),
    }];
    rebuild_locals(&types, locals, |_| {})
        .expect("a builtin arena nominal needs no user companion metadata");
}

fn unit_with_locals<'a>(
    types: &'a TypeTable,
    locals: Vec<radix_mir::MirLocal>,
    return_ty: MirType,
) -> LoweredMirUnit<'a> {
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Default::default(),
                },
                span: Default::default(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Default::default(),
        }],
    };
    let context = radix_mir::MirValidationContext::new(types);
    let validated = radix_mir::ValidatedMir::new(program, context)
        .expect("ordinary MIR validation does not check linked companion tables");
    LoweredMirUnit {
        interner: Interner::new(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    }
}

fn rebuild_locals<'a>(
    types: &'a TypeTable,
    locals: Vec<radix_mir::MirLocal>,
    setup: impl FnOnce(&mut radix_mir::MirValidationContext<'_>),
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut lowered = unit_with_locals(types, locals, vacuum);
    let (program, mut context) = lowered.validated.into_parts();
    setup(&mut context);
    lowered.validated = radix_mir::ValidatedMir::new(program, context)
        .expect("ordinary MIR validation does not check linked companion tables");
    rebuild_merged_validated(lowered, Path::new("linked.fab"), None, &HashMap::new())
}

#[test]
fn rebuild_merged_validated_rejects_unreferenced_arena_nominal() {
    // A nominal that only the linked type arena mentions (no body aggregate reference) still
    // needs its companion metadata: the boundary must not depend on a body reference to notice.
    let mut types = TypeTable::new();
    let strukt = DefId(4911);
    let enumeration = DefId(4912);
    let struct_ty = MirType::semantic(types.intern(Type::Struct(strukt)));
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enumeration)));
    let locals = vec![
        radix_mir::MirLocal {
            id: radix_mir::MirLocalId(0),
            ty: struct_ty,
            name: None,
            mutable: false,
            span: Default::default(),
        },
        radix_mir::MirLocal {
            id: radix_mir::MirLocalId(1),
            ty: enum_ty,
            name: None,
            mutable: false,
            span: Default::default(),
        },
    ];
    let errors = match rebuild_locals(&types, locals.clone(), |_| {}) {
        Ok(_) => panic!("link must reject a nominal without companion metadata"),
        Err(errors) => errors,
    };
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4911"))
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "struct_fields"))
    );

    let errors = match rebuild_locals(&types, locals, |context| {
        context.struct_fields.insert(strukt, Default::default());
        context.struct_field_order.insert(strukt, vec![]);
    }) {
        Ok(_) => panic!("link must reject an enum without a variant list"),
        Err(errors) => errors,
    };
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4912"))
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "enum_variants"))
    );
}

#[test]
fn collect_remapped_validation_rejects_unmapped_struct_def() {
    let types = TypeTable::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let def = DefId(4961);
    source.struct_fields.insert(def, Default::default());

    let mut entry_interner = Interner::new();
    let error = match collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("linked.fab"),
    ) {
        Ok(_) => panic!("link must reject an unmapped companion definition"),
        Err(error) => error,
    };
    assert_eq!(error, (def, "struct_fields"));
}

fn vacuum_signature(types: &TypeTable) -> MirFunctionSignature {
    MirFunctionSignature {
        params: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
    }
}

#[test]
fn collect_remapped_validation_rejects_unmapped_function_def() {
    let types = TypeTable::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let def = DefId(4971);
    source.functions.insert(def, vacuum_signature(&types));

    let mut entry_interner = Interner::new();
    let error = match collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("linked.fab"),
    ) {
        Ok(_) => panic!("link must reject a foreign function signature"),
        Err(error) => error,
    };
    assert_eq!(error, (def, "functions"));
}

#[test]
fn collect_remapped_validation_accepts_destination_function_def() {
    let types = TypeTable::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let source_def = DefId(4972);
    let destination = DefId(2_000_072);
    source
        .functions
        .insert(destination, vacuum_signature(&types));
    let mut source_rewrites = SourceRewrites::new();
    source_rewrites.insert(
        (Path::new("linked.fab").to_path_buf(), source_def),
        destination,
    );

    let mut entry_interner = Interner::new();
    let remapped = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &source_rewrites,
        Path::new("linked.fab"),
    )
    .expect("a linker-allocated destination identity needs no further mapping");
    assert!(remapped.functions.contains_key(&destination));
}

#[test]
fn collect_remapped_validation_rejects_unmapped_companion_source() {
    let types = TypeTable::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let companion = DefId(0x8000_0001);
    source.functions.insert(companion, vacuum_signature(&types));

    let mut entry_interner = Interner::new();
    let error = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("linked.fab"),
    );
    let error = match error {
        Ok(_) => panic!("a companion-flagged source id still needs a mapping"),
        Err(error) => error,
    };
    assert_eq!(error, (companion, "functions"));
}

#[test]
fn collect_remapped_validation_rejects_unmapped_method_and_route_defs() {
    let types = TypeTable::new();
    let mut entry_interner = Interner::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let method = DefId(4973);
    source.method_defs.insert(method);
    let error = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("linked.fab"),
    );
    let error = match error {
        Ok(_) => panic!("link must reject a foreign method identity"),
        Err(error) => error,
    };
    assert_eq!(error, (method, "method_defs"));

    let mut entry_interner = Interner::new();
    let mut source = radix_mir::MirValidationContext::new(&types);
    let handler = DefId(4974);
    source.ad_routes.insert("/linked".to_owned(), handler);
    let error = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut entry_interner,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &SourceRewrites::new(),
        Path::new("linked.fab"),
    );
    let error = match error {
        Ok(_) => panic!("link must reject a foreign route handler identity"),
        Err(error) => error,
    };
    assert_eq!(error, (handler, "ad_routes"));
}

fn function_with_call(
    id: u32,
    source: Option<DefId>,
    callee: MirCallee,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee,
                    args: vec![],
                },
                span: Default::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    }
}

fn function_returning(id: u32, source: Option<DefId>, return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    }
}

fn unit_with_program<'a>(
    types: &'a TypeTable,
    program: MirProgram,
    templates: Vec<MirFunction>,
) -> LoweredMirUnit<'a> {
    let context = radix_mir::MirValidationContext::new(types);
    let validated = radix_mir::ValidatedMir::new(program, context)
        .expect("ordinary MIR validation does not check linked function metadata");
    LoweredMirUnit {
        interner: Interner::new(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: templates,
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    }
}

#[test]
fn rebuild_merged_validated_accepts_definition_callee_resolved_by_body_source() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let caller = DefId(4921);
    let callee = DefId(4922);
    let program = MirProgram {
        functions: vec![
            function_with_call(0, Some(caller), MirCallee::definition(callee), vacuum),
            function_returning(1, Some(callee), vacuum),
        ],
    };
    rebuild_merged_validated(
        unit_with_program(&types, program, vec![]),
        Path::new("linked.fab"),
        None,
        &HashMap::new(),
    )
    .expect("a Definition callee resolved by a linked body source needs no context signature");
}

#[test]
fn rebuild_merged_validated_rejects_unresolved_definition_callee() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let caller = DefId(4931);
    let missing = DefId(4932);
    let program = MirProgram {
        functions: vec![function_with_call(
            0,
            Some(caller),
            MirCallee::definition(missing),
            vacuum,
        )],
    };
    let errors = match rebuild_merged_validated(
        unit_with_program(&types, program, vec![]),
        Path::new("linked.fab"),
        None,
        &HashMap::new(),
    ) {
        Ok(_) => panic!("link must reject a callable in neither companion table"),
        Err(errors) => errors,
    };
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4932"))
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "functions"))
    );
}

#[test]
fn rebuild_merged_validated_rejects_unresolved_template_callee() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let caller = DefId(4941);
    let missing = DefId(4942);
    let program = MirProgram {
        functions: vec![function_returning(0, Some(caller), vacuum)],
    };
    let template = function_with_call(0, None, MirCallee::definition(missing), vacuum);
    let errors = match rebuild_merged_validated(
        unit_with_program(&types, program, vec![template]),
        Path::new("linked.fab"),
        None,
        &HashMap::new(),
    ) {
        Ok(_) => panic!("link must reject a template callable outside both companion tables"),
        Err(errors) => errors,
    };
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("def_id", "4942"))
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| (arg.name, arg.value.as_str()) == ("table", "functions"))
    );
}

#[test]
fn linked_arena_variant_requires_variant_companions() {
    let variant = DefId(5801);
    let parent = DefId(5802);
    let mut types = TypeTable::new();
    types.intern(Type::Struct(variant));
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.variant_parents.insert(variant, parent);
    context.enum_variants.insert(parent, vec![variant]);
    let program = MirProgram { functions: vec![] };
    let check = |context: &radix_mir::MirValidationContext<'_>| {
        validate_linked_metadata(&program, &[], context, Path::new("linked.fab"))
    };
    let errors = check(&context).unwrap_err();
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "table" && arg.value == "variant_fields")
    );
    context.variant_fields.insert(variant, Default::default());
    context.variant_field_order.insert(variant, vec![]);
    check(&context).expect("complete variant metadata");
    context.struct_fields.insert(variant, Default::default());
    let errors = check(&context).unwrap_err();
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "table" && arg.value == "struct_field_order")
    );
}

#[test]
fn host_lane_launch_shifts_body_and_function_capture() {
    use radix_mir::{MirConstant, MirHostLaneCaptureMode, MirHostLaneLaunch};
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(2),
            captures: vec![MirHostLaneCaptureMode::Owned],
            min_parallel_lanes: 3,
        }),
        args: vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Function(MirFunctionId(4))),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    shift_runtime_call_ids(&mut call, 10);
    let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic else {
        panic!("missing descriptor")
    };
    assert_eq!(launch.body, MirFunctionId(12));
    assert_eq!(
        call.args[1],
        MirOperand::Constant(MirConstant::Function(MirFunctionId(14)))
    );
}

#[test]
fn conversion_shifts_recovery_and_struct_default_operands() {
    use radix_mir::{
        MirConstant, MirConversion, MirConversionFlavor, MirNamedOperand, MirStructFieldDefaults,
    };
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(TypeId(0)),
            target_ty: MirType::semantic(TypeId(0)),
            params: Vec::new(),
            recovery: Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                3,
            )))),
            recovery_block: None,
            struct_defaults: vec![MirStructFieldDefaults {
                def_id: DefId(702),
                fields: vec![MirNamedOperand {
                    name: Symbol(0),
                    value: MirOperand::Constant(MirConstant::Function(MirFunctionId(5))),
                }],
            }],
        }),
        args: Vec::new(),
        return_ty: MirType::semantic(TypeId(0)),
    };
    shift_runtime_call_ids(&mut call, 10);
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        panic!("missing conversion")
    };
    assert_eq!(
        conversion.recovery,
        Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            13
        ))))
    );
    assert_eq!(
        conversion.struct_defaults[0].fields[0].value,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(15)))
    );
}

#[test]
fn collect_remapped_validation_rewrites_method_signature_identity_and_types() {
    let types = TypeTable::new();
    let receiver = types.primitive(Primitive::Int);
    let argument = types.primitive(Primitive::String);
    let result = types.primitive(Primitive::Bool);
    let error = types.primitive(Primitive::Void);
    let mut source = radix_mir::MirValidationContext::new(&types);
    let method = DefId(4973);
    let destination = DefId(2_000_073);
    source.functions.insert(
        method,
        MirFunctionSignature {
            params: vec![
                radix_mir::MirParamSignature {
                    ty: MirType::semantic(receiver),
                    optional: false,
                },
                radix_mir::MirParamSignature {
                    ty: MirType::semantic(argument),
                    optional: true,
                },
            ],
            return_ty: MirType::semantic(result),
            error_ty: Some(MirType::semantic(error)),
        },
    );
    let mut rewrites = SourceRewrites::new();
    rewrites.insert((Path::new("linked.fab").to_path_buf(), method), destination);
    let remapped = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut Interner::new(),
        &[
            (receiver, argument),
            (argument, result),
            (result, error),
            (error, receiver),
        ],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &rewrites,
        Path::new("linked.fab"),
    )
    .expect("source method and its signature must remap");
    let sig = &remapped.functions[&destination];
    assert!(!remapped.functions.contains_key(&method));
    assert_eq!(sig.params[0].ty, MirType::semantic(argument));
    assert!(!sig.params[0].optional);
    assert_eq!(sig.params[1].ty, MirType::semantic(result));
    assert!(sig.params[1].optional);
    assert_eq!(sig.return_ty, MirType::semantic(error));
    assert_eq!(sig.error_ty, Some(MirType::semantic(receiver)));
}

#[test]
fn collect_remapped_validation_does_not_accept_foreign_ordering_destination() {
    let mut types = TypeTable::new();
    let destination = DefId(4099);
    types.ordering_contract = Some(destination);
    let mut source = radix_mir::MirValidationContext::new(&types);
    source
        .functions
        .insert(destination, vacuum_signature(&types));
    let mut rewrites = SourceRewrites::new();
    rewrites.insert((PathBuf::from("other.fab"), DefId(4096)), destination);
    let result = collect_remapped_validation(
        &source,
        &Interner::new(),
        &mut Interner::new(),
        &[],
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &types,
        &rewrites,
        Path::new("linked.fab"),
    );
    assert!(matches!(result, Err((def, "functions")) if def == destination));
}

#[test]
fn rewritten_parameter_rows_follow_nominal_destinations() {
    let types = TypeTable::new();
    let mut context = radix_mir::MirValidationContext::new(&types);
    let source_generic = DefId(4100);
    let source_plain = DefId(4101);
    let generic_dest = source_plain;
    let plain_dest = DefId(5000);
    let parameter = Symbol(42);
    context
        .struct_type_params
        .insert(source_generic, vec![parameter]);
    context.struct_type_params.insert(source_plain, vec![]);
    context
        .enum_type_params
        .insert(source_generic, vec![parameter]);
    context.enum_type_params.insert(source_plain, vec![]);
    let remap = HashMap::from([(source_generic, generic_dest), (source_plain, plain_dest)]);
    rewrite_validation_def_ids(&mut context, &HashMap::new(), &remap);
    assert_eq!(
        context.struct_type_params.get(&generic_dest),
        Some(&vec![parameter])
    );
    assert_eq!(context.struct_type_params.get(&plain_dest), Some(&vec![]));
    assert!(!context.struct_type_params.contains_key(&source_generic));
    assert_eq!(
        context.enum_type_params.get(&generic_dest),
        Some(&vec![parameter])
    );
    assert_eq!(context.enum_type_params.get(&plain_dest), Some(&vec![]));
}

#[test]
fn rewrite_lowered_type_ids_missing_field_names_struct_fields_and_literal_span() {
    let dir = crate::test_support::test_temp_dir("mir-e0470-linked-span");
    let unit_path = dir.join("caller.fab");
    let source_text = "fn header() {\n    let s = PlanSpec { name = 1 }\n}\n";
    let header_span = radix_module::lexer::Span::new(0, "fn header()".len() as u32);
    let literal_start = source_text.find("PlanSpec").expect("fixture literal") as u32;
    let literal_end = literal_start + "PlanSpec { name = 1 }".len() as u32;
    let literal_span = radix_module::lexer::Span::new(literal_start, literal_end);
    std::fs::write(&unit_path, source_text).expect("write caller fixture");

    let mut types = TypeTable::new();
    let num = types.primitive(Primitive::Int);
    let num_ty = MirType::semantic(num);
    let source_struct = DefId(4100);
    let dest_struct = DefId(4200);
    let struct_ty_id = types.intern(Type::Struct(source_struct));
    let dest_struct_ty_id = types.intern(Type::Struct(dest_struct));
    let struct_ty = MirType::semantic(struct_ty_id);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let mut interner = Interner::new();
    let name = interner.intern("name");
    let dtype = interner.intern("dtype");
    let shape = interner.intern("shape");

    // Source unit validates initially with only `name` required.
    let mut source = radix_mir::MirValidationContext::new(&types);
    source.interner = radix_mir::MirInterner::Owned(std::sync::Arc::new(interner.clone()));
    source
        .display_names
        .insert(source_struct, "PlanSpec".to_owned());
    source.struct_fields.insert(
        source_struct,
        HashMap::from([(name, num_ty)]).into_iter().collect(),
    );
    source.struct_field_order.insert(source_struct, vec![name]);

    let program = MirProgram {
        functions: vec![radix_mir::MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![radix_mir::MirLocal {
                id: radix_mir::MirLocalId(0),
                ty: struct_ty,
                name: None,
                mutable: false,
                span: header_span,
            }],
            temps: vec![],
            blocks: vec![radix_mir::MirBlock {
                id: radix_mir::MirBlockId(0),
                statements: vec![radix_mir::MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(radix_mir::MirLocalId(0)),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Struct(source_struct),
                            ty: struct_ty,
                            fields: radix_mir::MirAggregateFields::Named(vec![
                                radix_mir::MirNamedOperand {
                                    name,
                                    value: MirOperand::Constant(MirConstant::Int(1)),
                                },
                            ]),
                        },
                    },
                    span: literal_span,
                }],
                terminator: radix_mir::MirTerminator {
                    kind: radix_mir::MirTerminatorKind::Return(None),
                    span: header_span,
                },
                span: header_span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: header_span,
        }],
    };
    let validated = radix_mir::ValidatedMir::new(program, source)
        .expect("source unit validates before cross-package schema supplement");
    let lowered = LoweredMirUnit {
        interner: interner.clone(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    };

    // Linked supplement expands `PlanSpec` with required fields `dtype` and `shape`.
    let mut remapped = RemappedValidation::default();
    remapped
        .display_names
        .insert(dest_struct, "PlanSpec".to_owned());
    remapped.struct_fields.insert(
        dest_struct,
        HashMap::from([(name, num_ty), (dtype, num_ty), (shape, num_ty)]),
    );
    remapped
        .struct_field_order
        .insert(dest_struct, vec![name, dtype, shape]);

    let struct_remap = HashMap::from([(source_struct, dest_struct)]);
    let err = rewrite_lowered_type_ids(
        lowered,
        &[(struct_ty_id, dest_struct_ty_id)],
        &types,
        &HashMap::new(),
        &struct_remap,
        &remapped,
        &unit_path,
    )
    .expect_err("linked revalidation must reject the literal missing required fields");

    assert_eq!(err.len(), 1);
    let diag = &err[0];
    assert_eq!(
        diag.issue(),
        Some(radix_mir::validate::NAMED_AGGREGATE_MISSING_REQUIRED_FIELD)
    );
    assert_eq!(
        diag.message,
        "struct `PlanSpec` is missing required fields: `dtype`, `shape`"
    );
    assert_eq!(diag.span, Some(literal_span));
    assert_eq!(diag.line, Some(2));
    assert_eq!(diag.file, unit_path.to_string_lossy().as_ref());
}
