//! The default engine's kernel route prepares a package once, even when the JIT refuses the host
//! half and the run is refused (`ENGINE001`); nothing hands it to the interpreter.
//!
//! Preparation is counted through the product's library-cache seam, the same one the device-route
//! tests use. The JIT refusal is forced through the emission seam, so this test pins the route's
//! handling of a declined host half and not which programs the JIT currently declines.

use super::*;

#[test]
fn clif_device_bridge_does_not_suppress_possible_truncation() {
    assert!(!include_str!("clif_device.rs").contains("clippy::cast_possible_truncation"));
}

#[test]
fn integer_cell_tags_preserve_unsigned_u64_payloads() {
    assert_eq!(
        integer_cell_value(abi::TAG_INT as i32, -1),
        Some(Value::Int(-1))
    );
    assert_eq!(
        integer_cell_value(abi::TAG_U64 as i32, u64::MAX.cast_signed()),
        Some(Value::UInt(u64::MAX))
    );
}

#[test]
fn genus_field_tags_resolve_scalar_alias_chains() {
    use radix_types::{DefId, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let mut carriers = vec![
        (
            types.sized_numeric(Primitive::Float, NumericWidth::F32),
            abi::TAG_FLOAT32,
        ),
        (
            types.sized_numeric(Primitive::Float, NumericWidth::F64),
            abi::TAG_FLOAT,
        ),
        (types.primitive(Primitive::Float), abi::TAG_FLOAT),
        (types.primitive(Primitive::Int), abi::TAG_INT),
        (types.primitive(Primitive::Bool), abi::TAG_BOOL),
        (types.primitive(Primitive::String), abi::TAG_TEXT),
    ];
    for width in [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
        NumericWidth::U8,
        NumericWidth::U16,
        NumericWidth::U32,
        NumericWidth::U64,
    ] {
        carriers.push((types.sized_numeric(Primitive::Int, width), abi::TAG_INT));
    }
    for (carrier, tag) in carriers {
        let alias = types.intern(Type::Alias(DefId(90_001), carrier));
        let alias_chain = types.intern(Type::Alias(DefId(90_002), alias));
        for ty in [carrier, alias, alias_chain] {
            assert_eq!(
                genus_field_tag(MirType::semantic(ty), &types),
                i32::try_from(tag).ok(),
                "aliased scalar {ty:?} must keep its carrier's cell tag"
            );
        }
    }
}

#[test]
fn genus_field_tags_do_not_admit_aliased_unsupported_carriers() {
    use radix_types::{DefId, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = types.intern(Type::Array(scalar));
    let optional = types.intern(Type::Option(scalar));
    let narrow = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let record = types.intern(Type::Struct(DefId(90_003)));
    for carrier in [list, optional, narrow, record] {
        let alias = types.intern(Type::Alias(DefId(90_004), carrier));
        let chain = types.intern(Type::Alias(DefId(90_005), alias));
        for ty in [carrier, alias, chain] {
            assert_eq!(genus_field_tag(MirType::semantic(ty), &types), None);
        }
    }
}

/// Preserve aliases explicitly in valid MIR: source/package normalization can erase them,
/// which would let a source-only test miss the metadata collector's carrier mismatch.
#[test]
fn genus_metadata_covers_alias_fields_accepted_by_shared_layout() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
        MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        resolve_struct_layout,
    };
    use radix_types::{DefId, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let f32_type = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_type = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let alias = types.intern(Type::Alias(DefId(90_001), f32_type));
    let chain = types.intern(Type::Alias(DefId(90_002), alias));
    let integer_alias = types.intern(Type::Alias(DefId(90_003), i32_type));
    let def = DefId(90_004);
    let record = MirType::semantic(types.intern(Type::Struct(def)));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    // Intern in reverse declaration order to make accidental symbol sorting observable.
    let bias = interner.intern("bias");
    let scale = interner.intern("scale");
    let mut context = MirValidationContext::new(&types);
    context.struct_fields.insert(
        def,
        handroll::FxHashMap::from_iter([
            (scale, MirType::semantic(chain)),
            (bias, MirType::semantic(integer_alias)),
        ]),
    );
    context.struct_field_order.insert(def, vec![scale, bias]);
    let layout = resolve_struct_layout(record, &context).expect("alias fields have a layout");
    assert_eq!((layout.size, layout.align), (8, 4));

    let function = MirFunctionId(7);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: function,
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: record,
                mode: MirParamMode::Owned,
                span: Span::default(),
            }],
            locals: vec![],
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
            return_ty: void,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, context).expect("aliased-field MIR validates");
    let targets = handroll::FxHashSet::from_iter([function]);
    let specs = genus_cell_specs(&validated, &targets);
    let spec = specs
        .get(&function.0)
        .and_then(|row| row[0].as_ref())
        .expect("an admitted record's aliased fields need bridge metadata");
    assert_eq!(spec.def, def);
    assert_eq!(
        spec.fields,
        vec![
            (scale, i32::try_from(abi::TAG_FLOAT32).expect("tag fits")),
            (bias, i32::try_from(abi::TAG_INT).expect("tag fits")),
        ]
    );
}

#[test]
fn genus_metadata_resolves_size_generic_tensor_fields() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
        MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
    };
    use radix_types::{AppliedArg, DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let data = interner.intern("data");
    let bias = interner.intern("bias");
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let size_param = types.intern_index(IndexExpr::Param(n));
    let declared = MirType::semantic(types.tensor_with_shape(f32_ty, size_param));
    let def = DefId(90_101);
    let base = types.intern(Type::Struct(def));
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let four_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(four)]));
    let eight_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(eight)]));
    let alias = types.intern(Type::Alias(DefId(90_102), eight_ty));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let params = handroll::FxHashMap::from_iter([(def, vec![n])]);
    let fields = handroll::FxHashMap::from_iter([(
        def,
        handroll::FxHashMap::from_iter([(data, declared), (bias, MirType::semantic(f32_ty))]),
    )]);
    radix_mir::class_param::materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialize fields");
    let mut context = MirValidationContext::new(&types);
    context.struct_type_params = params;
    context.struct_fields = fields;
    context.struct_field_order.insert(def, vec![data, bias]);
    let function = MirFunctionId(71);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: function,
            source: None,
            name: None,
            params: [four_ty, alias, f32_ty]
                .into_iter()
                .enumerate()
                .map(|(i, ty)| MirParam {
                    local: MirLocalId(u32::try_from(i).unwrap()),
                    name: None,
                    ty: MirType::semantic(ty),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                })
                .collect(),
            locals: vec![],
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
            return_ty: void,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, context).expect("MIR validates");
    let specs = genus_cell_specs(&validated, &handroll::FxHashSet::from_iter([function]));
    let row = &specs[&function.0];
    for spec in &row[..2] {
        let spec = spec.as_ref().expect("specialized genus metadata");
        assert_eq!(spec.def, def);
        assert_eq!(
            spec.fields,
            vec![
                (data, abi::TAG_TENSOR as i32),
                (bias, abi::TAG_FLOAT32 as i32)
            ]
        );
    }
    assert!(row[2].is_none(), "scalar parameters are not genus values");
}

#[test]
fn genus_metadata_accepts_conflicting_specialized_field_schemas() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
        MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
    };
    use radix_types::{AppliedArg, DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let data = interner.intern("data");
    let bias = interner.intern("bias");
    let nested = interner.intern("nested");
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let size_param = types.intern_index(IndexExpr::Param(n));
    let declared = MirType::semantic(types.intern(Type::Vector(f32_ty, size_param)));
    let def = DefId(90_101);
    let base = types.intern(Type::Struct(def));
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let four_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(four)]));
    let eight_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(eight)]));
    let alias = types.intern(Type::Alias(DefId(90_102), eight_ty));
    let wrapper4 = DefId(90_103);
    let wrapper8 = DefId(90_104);
    let wrapper4_ty = types.intern(Type::Struct(wrapper4));
    let wrapper8_ty = types.intern(Type::Struct(wrapper8));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let params = handroll::FxHashMap::from_iter([(def, vec![n])]);
    let fields = handroll::FxHashMap::from_iter([
        (
            def,
            handroll::FxHashMap::from_iter([(data, declared), (bias, MirType::semantic(f32_ty))]),
        ),
        (
            wrapper4,
            handroll::FxHashMap::from_iter([(nested, MirType::semantic(four_ty))]),
        ),
        (
            wrapper8,
            handroll::FxHashMap::from_iter([(nested, MirType::semantic(alias))]),
        ),
    ]);
    radix_mir::class_param::materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialize fields");
    let mut context = MirValidationContext::new(&types);
    context.struct_type_params = params;
    context.struct_fields = fields;
    context.struct_field_order.insert(def, vec![data, bias]);
    context.struct_field_order.insert(wrapper4, vec![nested]);
    context.struct_field_order.insert(wrapper8, vec![nested]);
    let function = MirFunctionId(71);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: function,
            source: None,
            name: None,
            params: [four_ty, alias, four_ty, f32_ty, wrapper4_ty, wrapper8_ty]
                .into_iter()
                .enumerate()
                .map(|(i, ty)| MirParam {
                    local: MirLocalId(u32::try_from(i).unwrap()),
                    name: None,
                    ty: MirType::semantic(ty),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                })
                .collect(),
            locals: vec![],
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
            return_ty: void,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, context).expect("MIR validates");
    let mut defs = handroll::FxHashMap::default();
    let mut schemas = handroll::FxHashMap::default();
    let specs = genus_cell_specs_with_defs(
        &validated,
        None,
        &handroll::FxHashSet::from_iter([function]),
        &mut defs,
        &mut schemas,
    );
    let row = &specs[&function.0];
    let first = row[0].as_ref().expect("first vector schema");
    assert!(matches!(
        first.field_kinds[0],
        GenusFieldKind::Vector { lanes: 4, .. }
    ));
    assert!(matches!(
        row[1].as_ref().unwrap().field_kinds[0],
        GenusFieldKind::Vector { lanes: 8, .. }
    ));
    assert!(row[2].is_some());
    assert!(row[3].is_none(), "scalar parameters are not genus values");
    assert!(
        !defs.contains_key(&def),
        "conflicting schemas have no definition-only fallback"
    );
    assert!(schemas.contains_key(&four_ty));
    assert!(schemas.contains_key(&eight_ty));
    assert!(
        matches!(row[4].as_ref().unwrap().field_kinds[0], GenusFieldKind::Struct(ty) if ty == four_ty)
    );
    assert!(
        matches!(row[5].as_ref().unwrap().field_kinds[0], GenusFieldKind::Struct(ty) if ty == eight_ty)
    );
}

#[test]
fn genus_metadata_nested_specializations_roundtrip_writeback() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("nested-schema-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let mut types = radix_types::TypeTable::new();
        let mut interner = radix::module::lexer::Interner::new();
        let field = interner.intern("nested");
        let lanes_field = interner.intern("lanes");
        let inner_def = radix::module::hir::DefId(90111);
        let outer_def = radix::module::hir::DefId(90112);
        let key4 = types.intern(radix_types::Type::Struct(inner_def));
        let key8 = types.intern(radix_types::Type::Alias(
            radix::module::hir::DefId(90113),
            key4,
        ));
        with_bridge(arena, |state| {
            for (key, lanes) in [(key4, 4), (key8, 8)] {
                state.value_specs.genus_schemas.insert(
                    key,
                    GenusCellSpec {
                        def: inner_def,
                        name: "inner".into(),
                        fields: vec![(lanes_field, abi::TAG_LIST as i32)],
                        field_names: vec!["lanes".into()],
                        field_kinds: vec![GenusFieldKind::Vector {
                            lane_tag: abi::TAG_INT as i32,
                            lanes,
                        }],
                    },
                );
            }
            for (key, lanes) in [(key4, 4), (key8, 8)] {
                let spec = GenusCellSpec {
                    def: outer_def,
                    name: "outer".into(),
                    fields: vec![(field, abi::TAG_STRUCT as i32)],
                    field_names: vec!["nested".into()],
                    field_kinds: vec![GenusFieldKind::Struct(key)],
                };
                let items = (0..lanes).map(|i| Value::Int(i as i64)).collect();
                let inner = Value::Struct(
                    inner_def,
                    Rc::new(RefCell::new(handroll::FxHashMap::from_iter([(
                        lanes_field,
                        Value::Vector(Rc::new(RefCell::new(items))),
                    )]))),
                );
                let value = Value::Struct(
                    outer_def,
                    Rc::new(RefCell::new(handroll::FxHashMap::from_iter([(
                        field, inner,
                    )]))),
                );
                let (tag, bits) = encode_struct_from_spec(arena, state, &spec, &value);
                assert_eq!(tag, abi::TAG_STRUCT as i32);
                let decoded = genus_struct_value(arena, state, &spec, bits);
                assert_eq!(decoded, value);
                let Value::Struct(_, fields) = &decoded else {
                    unreachable!()
                };
                let inner = fields.borrow().get(&field).unwrap().clone();
                let Value::Struct(_, inner_fields) = inner else {
                    unreachable!()
                };
                let vector = inner_fields.borrow().get(&lanes_field).unwrap().clone();
                let Value::Vector(items) = vector else {
                    unreachable!()
                };
                items.borrow_mut()[0] = Value::Int(99);
                let (_, bits) = encode_struct_from_spec(arena, state, &spec, &decoded);
                assert_eq!(genus_struct_value(arena, state, &spec, bits), decoded);
            }
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn rejected_genus_schema_does_not_poison_later_specialization() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
        MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
    };
    use radix_types::{AppliedArg, DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let data = interner.intern("data");
    let nested = interner.intern("nested");
    let unsupported = interner.intern("unsupported");
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let size = types.intern_index(IndexExpr::Param(n));
    let vector = MirType::semantic(types.intern(Type::Vector(f32_ty, size)));
    let inner = DefId(90_201);
    let outer = DefId(90_202);
    let base = types.intern(Type::Struct(inner));
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let four_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(four)]));
    let eight_ty = types.intern(Type::Applied(base, vec![AppliedArg::Size(eight)]));
    let outer_ty = types.intern(Type::Struct(outer));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let params = handroll::FxHashMap::from_iter([(inner, vec![n])]);
    let fields = handroll::FxHashMap::from_iter([
        (inner, handroll::FxHashMap::from_iter([(data, vector)])),
        (
            outer,
            handroll::FxHashMap::from_iter([
                (nested, MirType::semantic(four_ty)),
                (unsupported, void),
            ]),
        ),
    ]);
    radix_mir::class_param::materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialize fields");
    let mut context = MirValidationContext::new(&types);
    context.struct_type_params = params;
    context.struct_fields = fields;
    context.struct_field_order.insert(inner, vec![data]);
    context
        .struct_field_order
        .insert(outer, vec![nested, unsupported]);
    let function = MirFunctionId(72);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: function,
            source: None,
            name: None,
            params: [outer_ty, eight_ty, eight_ty]
                .into_iter()
                .enumerate()
                .map(|(i, ty)| MirParam {
                    local: MirLocalId(u32::try_from(i).unwrap()),
                    name: None,
                    ty: MirType::semantic(ty),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                })
                .collect(),
            locals: vec![],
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
            return_ty: void,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, context).expect("MIR validates");
    let mut defs = handroll::FxHashMap::default();
    let mut schemas = handroll::FxHashMap::default();
    let specs = genus_cell_specs_with_defs(
        &validated,
        None,
        &handroll::FxHashSet::from_iter([function]),
        &mut defs,
        &mut schemas,
    );
    assert!(
        !schemas.contains_key(&four_ty),
        "rejected outer schema must not publish nested schemas"
    );
    assert!(schemas.contains_key(&eight_ty));
    assert!(defs.contains_key(&inner));
    let row = &specs[&function.0];
    assert!(row[0].is_none(), "unsupported outer schema remains refused");
    for slot in &row[1..] {
        let spec = slot.as_ref().expect("independent eight-lane schema");
        assert!(matches!(
            spec.field_kinds[0],
            GenusFieldKind::Vector { lanes: 8, .. }
        ));
    }
}

#[test]
fn tensor_duplicate_propagates_residency_download_failures() {
    use radix::module::lexer::Span;
    use radix_mir::MirFunctionId;
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{
        DeviceToken, ElementRange, KernelDispatcher, ResidencyHook,
    };
    use radix_mir_values::value::TensorValue;
    use radix_mir_values::{RunnerError, Value};
    use std::cell::RefCell;
    use std::rc::Rc;

    struct FailingDownload;

    impl KernelDispatcher for FailingDownload {
        fn dispatch(
            &mut self,
            _function: MirFunctionId,
            _args: &mut [Value],
            _span: Span,
        ) -> Result<Option<Value>, RunnerError> {
            Ok(None)
        }

        fn make_host_current(
            &mut self,
            _token: DeviceToken,
            _range: ElementRange,
        ) -> Result<(), RunnerError> {
            Err(RunnerError::internal_with_issue(
                Span::default(),
                "device fault while duplicating",
                "stub_device_fault",
            ))
        }
    }

    let hook: ResidencyHook = Rc::new(RefCell::new(FailingDownload));
    let tensor = TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.5, 2.5]), vec![2])
        .expect("typed tensor");
    tensor.mark_device_resident(DeviceToken(7), hook, false);
    let source = Rc::new(RefCell::new(tensor));

    let error =
        duplicate_tensor_value(&source.borrow()).expect_err("failed read must not return a copy");
    assert_eq!(error.issue, "stub_device_fault");
    assert!(source.borrow().take_residency_error().is_none());
}

#[test]
fn boxed_text_tensor_cells_roundtrip_through_get_set_and_flatten() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("text-tensor-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: fresh arena-owned lists; text_from_utf8 returns live ABI text handles.
        unsafe {
            for text in ["alpha", "βeta", ""] {
                let bits = faber_rt_clif::text_from_utf8(arena, text.as_bytes()) as i64;
                push_cell(arena, flat, abi::TAG_TEXT as i32, bits);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 3);
            push_cell(arena, index, abi::TAG_INT as i32, 1);
            let tensor = tensor_from_flat(arena, flat, shape, device::TENSOR_KIND_TEXT, 0, 0, 0);
            assert_eq!(read_text_cell(tensor_get(arena, tensor, index)), "βeta");
            let replacement = faber_rt_clif::text_from_utf8(arena, "γamma".as_bytes()) as i64;
            tensor_set(arena, tensor, index, abi::TAG_TEXT as i32, replacement);
            assert_eq!(read_text_cell(tensor_get(arena, tensor, index)), "γamma");
            assert_ne!(tensor_get_opt(arena, tensor, index), 0);
            let flattened = tensor_flatten(arena, tensor, abi::TAG_TEXT as i32);
            let cells = list_cells(arena, flattened);
            let actual: Vec<_> = cells
                .iter()
                .map(|&(tag, bits)| {
                    assert_eq!(tag, abi::TAG_TEXT as i32);
                    read_text_cell(bits)
                })
                .collect();
            assert_eq!(actual, ["alpha", "γamma", ""]);
            assert_eq!(tensor_kind_from_code(arena, device::TENSOR_KIND_TEXT), None);
            assert_eq!(
                tensor_kind_from_code(arena, device::TENSOR_KIND_F16),
                Some(DenseKind::F16)
            );
            assert_eq!(
                tensor_kind_from_code(arena, device::TENSOR_KIND_BF16),
                Some(DenseKind::BF16)
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn narrow_tensor_results_check_finished_cells_under_their_declared_width() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        for (kind, values) in [
            (device::TENSOR_KIND_I8, [-128, 0, 127]),
            (device::TENSOR_KIND_I16, [-32768, 300, 32767]),
            (device::TENSOR_KIND_U16, [0, 300, 65535]),
        ] {
            assert_eq!(kind_from_code(arena, kind), DenseKind::I64);
            for value in values {
                assert_eq!(
                    lift_result_value(arena, kind, None, Some(value)),
                    Value::Int(value as i64)
                );
            }
        }
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn integer_tensor_store_copies_checked_cells_without_aliasing_the_source() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-store-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: every list is arena-owned and the suffix byte slice lives through the call.
        unsafe {
            for value in [80, 2] {
                push_cell(arena, flat, abi::TAG_INT as i32, value);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            push_cell(arena, index, abi::TAG_INT as i32, 0);
            let source = tensor_from_flat(arena, flat, shape, device::TENSOR_KIND_I16, 0, 0, 0);
            let suffix = b" does not fit in `i8` (declaration)";
            let stored = tensor_store(
                arena,
                source,
                device::TENSOR_KIND_I8,
                suffix.as_ptr(),
                suffix.len() as i64,
            );
            assert_ne!(source, stored);
            assert_eq!(tensor_get(arena, stored, index), 80);
            tensor_set(arena, source, index, abi::TAG_INT as i32, 300);
            assert_eq!(tensor_get(arena, source, index), 300);
            assert_eq!(tensor_get(arena, stored, index), 80);
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime's C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn rank_extended_tensor_methods_round_f32_and_preserve_f64() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("rank-extended-tensor-method-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );

        fn tensor(arena: &Arena, values: &[f64], shape: &[i64], kind: i64) -> i64 {
            let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let extents = faber_rt_clif::__faber_clif_v1_list_new(arena);
            // SAFETY: these fresh lists belong to the live arena and are consumed below.
            unsafe {
                for value in values {
                    push_cell(
                        arena,
                        flat,
                        abi::TAG_FLOAT as i32,
                        i64::from_ne_bytes(value.to_bits().to_ne_bytes()),
                    );
                }
                for extent in shape {
                    push_cell(arena, extents, abi::TAG_INT as i32, *extent);
                }
                tensor_from_flat(arena, flat, extents, kind, 0, 0, 0)
            }
        }

        fn tensor_values(arena: &Arena, handle: i64) -> (Vec<i64>, Option<DenseKind>, Vec<Value>) {
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, handle);
                let tensor = tensor.borrow();
                (
                    tensor.shape.clone(),
                    tensor.data.kind(),
                    tensor.logical_values().expect("tensor values"),
                )
            })
        }

        let left_f32 = tensor(
            arena,
            &[
                f64::from(1.38_f32),
                f64::from(2.37_f32),
                f64::from(3.11_f32),
                f64::from(4.13_f32),
            ],
            &[2, 2],
            device::DENSE_KIND_F32,
        );
        let bias_f32 = tensor(
            arena,
            &[f64::from(0.1_f32), f64::from(0.2_f32)],
            &[2],
            device::DENSE_KIND_F32,
        );
        let row_bias_f32 = tensor(
            arena,
            &[
                f64::from(0.1_f32),
                f64::from(0.2_f32),
                f64::from(0.1_f32),
                f64::from(0.2_f32),
            ],
            &[2, 2],
            device::DENSE_KIND_F32,
        );
        // SAFETY: all handles are registered tensors owned by this live bridge.
        let rank_broadcast = unsafe {
            tensor_method(
                arena,
                0,
                abi::TAG_TENSOR as i32,
                left_f32,
                abi::TAG_TENSOR as i32,
                bias_f32,
                device::DENSE_KIND_F32,
            )
        };
        // SAFETY: the operands have the same shape and use the explicit lift entry point.
        let explicit_broadcast = unsafe {
            tensor_lift(
                arena,
                0,
                abi::TAG_TENSOR as i32,
                left_f32,
                abi::TAG_TENSOR as i32,
                row_bias_f32,
                device::DENSE_KIND_F32,
            )
        };
        let (method_shape, method_kind, method_values) = tensor_values(arena, rank_broadcast);
        let (lift_shape, lift_kind, lift_values) = tensor_values(arena, explicit_broadcast);
        assert_eq!(method_shape, [2, 2]);
        assert_eq!(method_kind, None);
        assert_eq!(lift_shape, method_shape);
        assert_eq!(lift_kind, method_kind);
        assert_eq!(method_values, lift_values);
        // The host rule keeps the `f64` carrier for an `f32` elementwise result that does not
        // read back exactly, so the first cell is the exact sum of the two `f32` operands.
        assert_eq!(
            method_values[0],
            Value::Float(f64::from(1.38_f32) + f64::from(0.1_f32))
        );

        let left_f64_value = 1.3800000000000001_f64;
        let bias_f64_value = 0.1_f64;
        let left_f64 = tensor(
            arena,
            &[left_f64_value, 2.3, 3.3, 4.3],
            &[2, 2],
            device::DENSE_KIND_F64,
        );
        let bias_f64 = tensor(arena, &[bias_f64_value, 0.2], &[2], device::DENSE_KIND_F64);
        // SAFETY: all handles are registered tensors owned by this live bridge.
        let f64_result = unsafe {
            tensor_method(
                arena,
                0,
                abi::TAG_TENSOR as i32,
                left_f64,
                abi::TAG_TENSOR as i32,
                bias_f64,
                device::DENSE_KIND_F64,
            )
        };
        let (f64_shape, f64_kind, f64_values) = tensor_values(arena, f64_result);
        assert_eq!(f64_shape, [2, 2]);
        assert_eq!(f64_kind, Some(DenseKind::F64));
        let Value::Float(f64_first) = f64_values[0] else {
            panic!("f64 tensor method result is not floating point");
        };
        assert_eq!(f64_first, left_f64_value + bias_f64_value);
        assert_ne!(f64_first, f64::from(narrow_f64(f64_first)));

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn extended_tensor_arithmetic_rounds_f32_results_before_tensor_storage() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-f32-arithmetic-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: all cells and tensors belong to this run's arena and registry.
        let status = unsafe {
            for value in [1.0_f64, 3.0] {
                push_cell(
                    arena,
                    flat,
                    abi::TAG_FLOAT as i32,
                    i64::from_ne_bytes(value.to_bits().to_ne_bytes()),
                );
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            let source = tensor_from_flat(arena, flat, shape, device::DENSE_KIND_F32, 0, 0, 0);
            let result = tensor_arithmetic(
                arena,
                3,
                abi::TAG_TENSOR as i32,
                source,
                abi::TAG_FLOAT as i32,
                i64::from_ne_bytes(3.0_f64.to_bits().to_ne_bytes()),
                device::DENSE_KIND_F32,
            );
            let actual = tensor_flatten(arena, result, abi::TAG_FLOAT as i32);
            let cells = list_cells(arena, actual);
            let values: Vec<f64> = cells
                .into_iter()
                .map(|(_, bits)| f64::from_bits(bits as u64))
                .collect();
            let expected = [f64::from(1.0_f32 / 3.0), 1.0];
            let kind = with_bridge(arena, |state| {
                lookup_tensor(arena, state, result).borrow().data.kind()
            });
            i32::from(values != expected || kind != Some(DenseKind::F32))
        };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Mask comparisons, mask logic and lane select follow the interpreter's verdicts through
/// the bridge: a comparison stores one boolean cell per element, `non`/`et`/`aut` combine
/// those cells without skipping either side, and a select reads both branches before the
/// mask picks each stored cell, with a broadcast scalar branch beside a tensor branch.
#[test]
fn tensor_mask_logic_and_select_follow_the_interpreter_verdicts() {
    /// One registered tensor's flattened cells as raw bits, in row-major order.
    ///
    /// # Safety
    ///
    /// The handle names a registered tensor of a live run, and the fresh flat list stays
    /// live for the enclosing entry.
    unsafe fn cells(arena: &Arena, handle: i64, tag: i32) -> Vec<i64> {
        // SAFETY: the handle names a registered tensor, and the fresh flat list stays live
        // for the enclosing entry.
        unsafe {
            let flat = tensor_flatten(arena, handle, tag);
            list_cells(arena, flat)
                .into_iter()
                .map(|(_, bits)| bits)
                .collect()
        }
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-mask-logic-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let float_bits = |value: f64| i64::from_ne_bytes(value.to_bits().to_ne_bytes());
        // SAFETY: every handle names a tensor of this run's registry, and each fresh flat
        // list is consumed before another is created.
        let status = unsafe {
            let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for value in [1.0_f64, 3.0] {
                push_cell(arena, flat, abi::TAG_FLOAT as i32, float_bits(value));
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            let source = tensor_from_flat(arena, flat, shape, device::DENSE_KIND_F32, 0, 0, 0);
            // `source ≻ 2.0` gives [false, true]; `non`, `et` and `aut` recombine it.
            let greater = tensor_arithmetic(
                arena,
                14,
                abi::TAG_TENSOR as i32,
                source,
                abi::TAG_FLOAT as i32,
                float_bits(2.0),
                device::DENSE_KIND_BOOL,
            );
            let negated = tensor_arithmetic(
                arena,
                17,
                abi::TAG_TENSOR as i32,
                greater,
                0,
                0,
                device::DENSE_KIND_BOOL,
            );
            let conjoined = tensor_arithmetic(
                arena,
                18,
                abi::TAG_TENSOR as i32,
                greater,
                abi::TAG_BOOL as i32,
                1,
                device::DENSE_KIND_BOOL,
            );
            let disjoined = tensor_arithmetic(
                arena,
                19,
                abi::TAG_TENSOR as i32,
                greater,
                abi::TAG_TENSOR as i32,
                negated,
                device::DENSE_KIND_BOOL,
            );
            // The mask picks between the tensor's own lanes and a broadcast scalar.
            let picked = tensor_select(
                arena,
                abi::TAG_TENSOR as i32,
                greater,
                abi::TAG_TENSOR as i32,
                source,
                abi::TAG_FLOAT as i32,
                float_bits(0.5),
                device::DENSE_KIND_F32,
            );
            let flags = |handle: i64| {
                cells(arena, handle, abi::TAG_BOOL as i32)
                    .into_iter()
                    .map(|bits| bits != 0)
                    .collect::<Vec<_>>()
            };
            let lanes = cells(arena, picked, abi::TAG_FLOAT as i32)
                .into_iter()
                .map(|bits| f64::from_bits(bits as u64))
                .collect::<Vec<_>>();
            i32::from(
                flags(greater) != [false, true]
                    || flags(negated) != [true, false]
                    || flags(conjoined) != [false, true]
                    || flags(disjoined) != [true, true]
                    || lanes != [0.5, 3.0],
            )
        };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Optional-element tensors cross the bridge as boxed cells under the optional kind: a
/// flat list of optional cells fills a `T ∪ none` tensor (a none cell is null bits, a
/// present one a boxed carrier), and the coalesce lift fills each none cell with the
/// fallback carrier, storing the present carriers under the declared inner kind.
#[test]
fn optional_tensor_cells_coalesce_through_the_bridge() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("optional-tensor-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        // SAFETY: fresh arena-owned lists stay live for the enclosing entry, and the
        // optional boxes the from-flat call reads are arena-owned with it.
        let status = unsafe {
            let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
            let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            // `[1, null, 3, null]` as optional cells: present cells box their carrier.
            for cell in [Some(1_i64), None, Some(3), None] {
                let bits = match cell {
                    Some(value) => {
                        faber_rt_clif::__faber_clif_v1_opt_some(arena, abi::TAG_INT as i32, value)
                            as i64
                    }
                    None => 0,
                };
                push_cell(arena, flat, abi::TAG_OPT as i32, bits);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 4);
            assert_eq!(tensor_kind_from_code(arena, device::TENSOR_KIND_OPT), None);
            let holes = tensor_from_flat(arena, flat, shape, device::TENSOR_KIND_OPT, 0, 0, 0);
            // `holes coalesce each 0` gives `[1, 0, 3, 0]` under the integer kind.
            let zeroed = tensor_arithmetic(
                arena,
                20,
                abi::TAG_TENSOR as i32,
                holes,
                abi::TAG_INT as i32,
                0,
                device::DENSE_KIND_I64,
            );
            let flattened = tensor_flatten(arena, zeroed, abi::TAG_INT as i32);
            let actual = list_cells(arena, flattened);
            let expected = [1_i64, 0, 3, 0];
            i32::from(
                actual.len() != expected.len()
                    || actual
                        .iter()
                        .zip(expected)
                        .any(|(&(tag, bits), value)| tag != abi::TAG_INT as i32 || bits != value),
            )
        };
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        status
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn floating_result_cells_round_only_f32_and_keep_ieee_values() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        for value in [
            1.0 / 3.0,
            1.0 + 2.0_f64.powi(-24),
            1.0 + 3.0 * 2.0_f64.powi(-24),
            0.0,
            -0.0,
            2.0_f64.powi(-149),
            2.0_f64.powi(-150),
            -2.0_f64.powi(-150),
            f64::from(f32::from_bits(1)),
            f64::from(f32::from_bits(1)) / 2.0,
            f64::from(f32::MAX) * 2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            for kind in [device::DENSE_KIND_F32, device::DENSE_KIND_F64] {
                let Value::Float(actual) = lift_result_value(arena, kind, Some(value), None) else {
                    return 1;
                };
                #[allow(clippy::cast_possible_truncation)]
                let expected = if kind == device::DENSE_KIND_F32 {
                    f64::from(value as f32)
                } else {
                    value
                };
                if actual.to_bits() != expected.to_bits() && !(actual.is_nan() && expected.is_nan())
                {
                    return 2;
                }
                let tensor = lift_result_tensor(
                    arena,
                    vec![Value::Float(actual)],
                    kind_from_code(arena, kind),
                    vec![1],
                );
                let Some(Value::Float(stored)) = tensor.borrow().value_at(0) else {
                    return 3;
                };
                if stored.to_bits() != expected.to_bits() && !(stored.is_nan() && expected.is_nan())
                {
                    return 4;
                }
            }
        }
        let empty = lift_result_tensor(arena, Vec::new(), DenseKind::F32, vec![0]);
        i32::from(empty.borrow().data.kind() != Some(DenseKind::F32))
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn extended_tensor_arithmetic_keeps_floor_signs_broadcasts_and_exact_extrema() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-arithmetic-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: all cells and tensors belong to this run's arena and registry.
        unsafe {
            for value in [-7, 7, i64::MAX] {
                push_cell(arena, flat, abi::TAG_INT as i32, value);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 3);
            let source = tensor_from_flat(arena, flat, shape, device::DENSE_KIND_I64, 0, 0, 0);
            for (op, scalar, expected) in [
                (3, 2, vec![-4, 3, i64::MAX / 2]),
                (3, -2, vec![3, -4, -4_611_686_018_427_387_904]),
                (4, 2, vec![1, 1, 1]),
                (4, -2, vec![-1, -1, -1]),
                (5, 0, vec![7, -7, -i64::MAX]),
                (7, i64::MAX - 1, vec![i64::MAX - 1, i64::MAX - 1, i64::MAX]),
                (8, -8, vec![-8, -8, -8]),
            ] {
                let result = tensor_arithmetic(
                    arena,
                    op,
                    abi::TAG_TENSOR as i32,
                    source,
                    abi::TAG_INT as i32,
                    scalar,
                    device::DENSE_KIND_I64,
                );
                let actual = tensor_flatten(arena, result, abi::TAG_INT as i32);
                assert_eq!(
                    list_cells(arena, actual)
                        .into_iter()
                        .map(|(_, bits)| bits)
                        .collect::<Vec<_>>(),
                    expected
                );
            }
            let absolute = tensor_map(arena, source, 0, device::DENSE_KIND_I64);
            let actual = tensor_flatten(arena, absolute, abi::TAG_INT as i32);
            assert_eq!(
                list_cells(arena, actual)
                    .into_iter()
                    .map(|(_, bits)| bits)
                    .collect::<Vec<_>>(),
                [7, 7, i64::MAX]
            );
            let result = tensor_arithmetic(
                arena,
                6,
                abi::TAG_TENSOR as i32,
                source,
                abi::TAG_INT as i32,
                2,
                device::DENSE_KIND_F64,
            );
            let actual = tensor_flatten(arena, result, abi::TAG_FLOAT as i32);
            let cells = list_cells(arena, actual);
            assert_eq!(f64::from_bits(cells[0].1 as u64), -3.5);
            assert_eq!(f64::from_bits(cells[1].1 as u64), 3.5);
            let unsigned = Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::U64(vec![u64::MAX]),
                    vec![1],
                )
                .expect("typed unsigned tensor"),
            ));
            let unsigned = with_bridge(arena, |state| tensor_handle(state, &unsigned));
            let result = tensor_arithmetic(
                arena,
                6,
                abi::TAG_TENSOR as i32,
                unsigned,
                abi::TAG_INT as i32,
                2,
                device::DENSE_KIND_F64,
            );
            let actual = tensor_flatten(arena, result, abi::TAG_FLOAT as i32);
            let bits = u64::from_ne_bytes(list_cells(arena, actual)[0].1.to_ne_bytes());
            assert_eq!(
                f64::from_bits(bits),
                value_as_float(arena, &Value::UInt(u64::MAX)) / 2.0
            );
            let actual = tensor_flatten(arena, source, abi::TAG_INT as i32);
            assert_eq!(
                list_cells(arena, actual)
                    .into_iter()
                    .map(|(_, bits)| bits)
                    .collect::<Vec<_>>(),
                [-7, 7, i64::MAX]
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Literal binary64 oracles cover the half-even boundaries, without consulting the
/// same conversion helper as the implementation under test.
#[test]
fn integer_true_division_rounds_signed_and_unsigned_cells_to_nearest_even() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-division-rounding-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let signed = radix_mir_values::dense::DenseStorage::I64(vec![
            i64::MIN,
            i64::MAX,
            -9_007_199_254_740_993,
            -9_007_199_254_740_995,
            9_007_199_254_740_993,
            9_007_199_254_740_995,
        ]);
        let unsigned = radix_mir_values::dense::DenseStorage::U64(vec![
            u64::MAX,
            9_223_372_036_854_776_831,
            9_223_372_036_854_776_832,
            9_223_372_036_854_776_833,
        ]);
        for (storage, expected) in [
            (
                signed,
                vec![
                    -4_611_686_018_427_387_904.0_f64,
                    4_611_686_018_427_387_904.0,
                    -4_503_599_627_370_496.0,
                    -4_503_599_627_370_498.0,
                    4_503_599_627_370_496.0,
                    4_503_599_627_370_498.0,
                ],
            ),
            (
                unsigned,
                vec![
                    9_223_372_036_854_775_808.0,
                    4_611_686_018_427_387_904.0,
                    4_611_686_018_427_387_904.0,
                    4_611_686_018_427_388_928.0,
                ],
            ),
        ] {
            let count = i64::try_from(expected.len()).expect("small test tensor");
            let source = Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(storage, vec![count]).expect("typed tensor"),
            ));
            let source = with_bridge(arena, |state| tensor_handle(state, &source));
            for divisor in [2_i64, -2] {
                // SAFETY: source is registered in this live arena; all ABI tags match.
                let result = unsafe {
                    tensor_arithmetic(
                        arena,
                        6,
                        i32::try_from(abi::TAG_TENSOR).expect("tensor tag fits"),
                        source,
                        i32::try_from(abi::TAG_INT).expect("integer tag fits"),
                        divisor,
                        device::DENSE_KIND_F64,
                    )
                };
                with_bridge(arena, |state| {
                    let result = lookup_tensor(arena, state, result);
                    for (index, expected) in expected.iter().enumerate() {
                        let expected = if divisor < 0 { -*expected } else { *expected };
                        let Some(Value::Float(actual)) = result.borrow().value_at(index) else {
                            panic!("division must produce a floating cell");
                        };
                        assert_eq!(actual.to_bits(), expected.to_bits(), "cell {index}");
                    }
                });
            }
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_extrema_propagate_nan_and_preserve_ieee_zero_signs() {
    for maximum in [true, false] {
        for (left, right) in [(f64::NAN, 1.0), (1.0, f64::NAN)] {
            assert!(tensor_float_extremum(left, right, maximum).is_nan());
        }
        for (left, right) in [(0.0, -0.0), (-0.0, 0.0)] {
            let expected: f64 = if maximum { 0.0 } else { -0.0 };
            assert_eq!(
                tensor_float_extremum(left, right, maximum).to_bits(),
                expected.to_bits()
            );
        }
        assert_eq!(
            tensor_float_extremum(-0.0, -0.0, maximum).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            tensor_float_extremum(0.0, 0.0, maximum).to_bits(),
            0.0_f64.to_bits()
        );
    }
}

#[test]
fn transpose_shares_storage_and_materialize_copies_logical_order() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-transpose-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                vec![2, 3],
            )
            .expect("typed tensor"),
        ));
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        // SAFETY: handles remain live in this run's arena and bridge registry.
        let (view, copy) = unsafe {
            let view = tensor_transpose(arena, handle);
            let copy = tensor_materialize(arena, view);
            (view, copy)
        };
        with_bridge(arena, |state| {
            let view = lookup_tensor(arena, state, view);
            let copy = lookup_tensor(arena, state, copy);
            let expected = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
                .into_iter()
                .map(Value::Float)
                .collect::<Vec<_>>();
            assert_eq!(view.borrow().shape, [3, 2]);
            assert_eq!(
                (0..6)
                    .map(|index| view.borrow().value_at(index).expect("view cell"))
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(copy.borrow().shape, [3, 2]);
            assert_eq!(copy.borrow().strides, [2, 1]);
            assert!(copy.borrow().is_contiguous());
            assert_eq!(
                (0..6)
                    .map(|index| copy.borrow().value_at(index).expect("materialized cell"))
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(std::sync::Arc::ptr_eq(
                &source.borrow().data,
                &view.borrow().data
            ));
            assert!(!std::sync::Arc::ptr_eq(
                &source.borrow().data,
                &copy.borrow().data
            ));
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_extrema_keep_nonzero_ties_and_order_adjacent_values() {
    let values = [
        f64::NEG_INFINITY,
        -f64::MAX,
        -1.0,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0,
        f64::from_bits(1.0_f64.to_bits() + 1),
        f64::MAX,
        f64::INFINITY,
    ];
    for &left in &values {
        for &right in &values {
            for maximum in [false, true] {
                let expected = if maximum {
                    left.max(right)
                } else {
                    left.min(right)
                };
                assert_eq!(
                    tensor_float_extremum(left, right, maximum).to_bits(),
                    expected.to_bits(),
                    "left={left:?}, right={right:?}, maximum={maximum}"
                );
            }
        }
    }
}

#[test]
fn tensor_extremum_bridge_folds_cells_and_returns_identity_for_empty_input() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-extremum-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let tensor_handle_for = |values, shape| {
            let value = tensor_value_kind(values, Some(DenseKind::F64), shape, Span::default())
                .expect("float tensor");
            with_bridge(arena, |state| {
                let Value::Tensor(tensor) = value else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        let nonempty = tensor_handle_for(
            vec![Value::Float(-3.0), Value::Float(5.0), Value::Float(1.25)],
            vec![3],
        );
        let empty = tensor_handle_for(Vec::new(), vec![0]);
        let identity_value = 2.5_f64;
        let identity = faber_rt_clif::__faber_clif_v1_opt_some(
            arena,
            abi::TAG_FLOAT as i32,
            i64::from_ne_bytes(identity_value.to_bits().to_ne_bytes()),
        );
        // SAFETY: all handles and the optional payload belong to this live arena.
        unsafe {
            let maximum = tensor_extremum(arena, nonempty, 1, identity);
            assert_eq!(
                f64::from_bits(faber_rt_clif::__faber_clif_v1_opt_bits(arena, maximum) as u64),
                5.0
            );
            let empty_result = tensor_extremum(arena, empty, 1, identity);
            assert_eq!(empty_result, identity);
            assert_eq!(
                f64::from_bits(faber_rt_clif::__faber_clif_v1_opt_bits(arena, empty_result) as u64),
                identity_value
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn reshape_shares_storage_and_materialize_owns_a_logical_copy() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-view-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::F32(vec![1.0, 2.0, 3.0, 4.0]),
                vec![2, 2],
            )
            .expect("typed tensor"),
        ));
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: all lists and tensor handles remain live in this arena/registry.
        unsafe {
            push_cell(arena, shape, abi::TAG_INT as i32, 4);
            let view = tensor_reshape(arena, handle, shape);
            let copy = tensor_materialize(arena, view);
            with_bridge(arena, |state| {
                let view = lookup_tensor(arena, state, view);
                let copy = lookup_tensor(arena, state, copy);
                assert_eq!(view.borrow().shape, [4]);
                assert_eq!(copy.borrow().shape, [4]);
                assert!(std::sync::Arc::ptr_eq(
                    &source.borrow().data,
                    &view.borrow().data
                ));
                assert!(!std::sync::Arc::ptr_eq(
                    &source.borrow().data,
                    &copy.borrow().data
                ));
                source
                    .borrow()
                    .set_value_at(1, Value::Float(99.0))
                    .expect("write");
                assert_eq!(view.borrow().value_at(1), Some(Value::Float(99.0)));
                assert_eq!(copy.borrow().value_at(1), Some(Value::Float(2.0)));
            });
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_unary_edges_preserve_unsigned_abs_and_activation_ieee_values() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-unary-edges"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let register = |values, kind| {
            with_bridge(arena, |state| {
                let Value::Tensor(tensor) =
                    tensor_value_kind(values, Some(kind), vec![1], Span::default())
                        .expect("tensor")
                else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        let cells = |handle| {
            with_bridge(arena, |state| {
                lookup_tensor(arena, state, handle)
                    .borrow()
                    .logical_values()
                    .expect("logical cells")
            })
        };
        let signed = register(vec![Value::Int(i64::MIN)], DenseKind::I64);
        // SAFETY: registered tensor handles and live arena.
        let absolute = unsafe { tensor_map(arena, signed, 0, device::DENSE_KIND_U64) };
        assert_eq!(cells(absolute), [Value::UInt(1_u64 << 63)]);
        for value in [f64::NAN, -0.0] {
            let input = register(vec![Value::Float(value)], DenseKind::F64);
            // SAFETY: registered tensor handle and live arena.
            let relu = unsafe { tensor_map(arena, input, 100, device::DENSE_KIND_F64) };
            let Value::Float(actual) = cells(relu)[0] else {
                panic!("float carrier")
            };
            assert_eq!(actual.to_bits(), value.max(0.0).to_bits());
        }
        let input = register(vec![Value::Float(1.0)], DenseKind::F32);
        // SAFETY: registered tensor handle and live arena.
        let gelu = unsafe { tensor_map(arena, input, 101, device::DENSE_KIND_F32) };
        let expected = 0.5 * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * 1.044_715).tanh());
        assert_eq!(cells(gelu), [Value::Float(expected)]);
        let input = register(vec![Value::Float(0.5)], DenseKind::F32);
        // SAFETY: registered tensor handles and live arena.
        let tanh = unsafe { tensor_map(arena, input, 107, device::DENSE_KIND_F32) };
        assert_eq!(cells(tanh), [Value::Float(0.5_f64.tanh())]);
        let input = register(vec![Value::Int(3)], DenseKind::I32);
        // SAFETY: registered tensor handle and live arena.
        let promoted = unsafe { tensor_map(arena, input, 102, device::DENSE_KIND_F64) };
        assert_eq!(cells(promoted), [Value::Float(3.0)]);
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_row_bridge_preserves_batches_and_unrounded_normalization_cells() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-row-edges"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let register = |values: Vec<f64>, shape| {
            with_bridge(arena, |state| {
                let values = values.into_iter().map(Value::Float).collect();
                let Value::Tensor(tensor) =
                    tensor_value_kind(values, Some(DenseKind::F32), shape, Span::default())
                        .expect("tensor")
                else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        let cells = |handle| {
            with_bridge(arena, |state| {
                lookup_tensor(arena, state, handle)
                    .borrow()
                    .logical_values()
                    .expect("logical cells")
            })
        };
        let input = register(vec![0.0; 8], vec![2, 1, 2, 2]);
        // SAFETY: registered handles and live arena; causal softmax masks each matrix separately.
        let causal = unsafe { tensor_rows::tensor_rows(arena, input, 1, -1, 0.0, 0, 0) };
        assert_eq!(
            cells(causal),
            [1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5].map(Value::Float)
        );
        assert_eq!(cells(input), vec![Value::Float(0.0); 8]);
        let input = register(vec![1.0, 2.0], vec![1, 2]);
        let gamma = register(vec![1.0, 2.0], vec![2]);
        let beta = register(vec![0.25, -0.25], vec![2]);
        let epsilon = 0.00001;
        // SAFETY: registered same-axis affine tensors and live arena.
        let rms = unsafe { tensor_rows::tensor_rows(arena, input, 2, 1, epsilon, gamma, 0) };
        let scale = f64::from(1.0_f32 / (2.5_f32 + epsilon as f32).sqrt());
        assert_eq!(
            cells(rms),
            [Value::Float(scale), Value::Float(2.0 * scale * 2.0)]
        );
        // SAFETY: registered same-axis affine tensors and live arena.
        let layer = unsafe { tensor_rows::tensor_rows(arena, input, 3, 1, epsilon, gamma, beta) };
        let scale = 1.0 / (0.25 + epsilon).sqrt();
        assert_eq!(
            cells(layer),
            [
                Value::Float(-0.5 * scale + 0.25),
                Value::Float(0.5 * scale * 2.0 - 0.25)
            ]
        );
        let logits = register(vec![0.0, 0.0, 0.0, 0.0], vec![2, 2]);
        let targets = register(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        // SAFETY: registered equal-shaped targets and logits and live arena.
        let loss = unsafe { tensor_rows::tensor_rows(arena, logits, 4, -1, 0.0, targets, 0) };
        assert_eq!(f64::from_bits(loss as u64), -(0.5_f64).ln());
        let logits = register(vec![1000.0, -1000.0, 0.0, 0.0], vec![2, 2]);
        let targets = register(vec![0.0, 1.0, 1.0, 0.0], vec![2, 2]);
        // SAFETY: registered equal-shaped targets and logits and live arena.
        let loss = unsafe { tensor_rows::tensor_rows(arena, logits, 4, -1, 0.0, targets, 0) };
        // Extreme logits stay finite under max-subtracted log-softmax; the
        // epsilon-biased form this route replaced returned `ln(1e7)` here.
        assert_eq!(f64::from_bits(loss as u64), (2000.0 + 2.0_f64.ln()) / 2.0);
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn host_tensor_views_share_storage_and_integer_mean_uses_binary64() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("host-view-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = tensor_value_kind(
            vec![Value::Int(1), Value::Int(3), Value::Int(5)],
            Some(DenseKind::I64),
            vec![1, 3],
            Span::default(),
        )
        .expect("source tensor");
        let empty = tensor_value_kind(Vec::new(), Some(DenseKind::I64), vec![0], Span::default())
            .expect("empty tensor");
        let (source, empty) = with_bridge(arena, |state| {
            let Value::Tensor(source) = source else {
                panic!("tensor")
            };
            let Value::Tensor(empty) = empty else {
                panic!("tensor")
            };
            (tensor_handle(state, &source), tensor_handle(state, &empty))
        });
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: the lists and tensor handles are live in this run.
        unsafe {
            assert_eq!(tensor_mean(arena, source).to_bits(), 3.0_f64.to_bits());
            assert!(tensor_mean(arena, empty).is_nan());
            for extent in [2, 4, 3] {
                push_cell(arena, shape, abi::TAG_INT as i32, extent);
            }
            let expanded = tensor_expand(arena, source, shape);
            let transposed = tensor_transpose(arena, expanded);
            assert_eq!(tensor_mean(arena, expanded), 3.0);
            assert_eq!(tensor_mean(arena, transposed), 3.0);
            with_bridge(arena, |state| {
                let source = lookup_tensor(arena, state, source);
                let expanded = lookup_tensor(arena, state, expanded);
                let transposed = lookup_tensor(arena, state, transposed);
                assert!(std::sync::Arc::ptr_eq(
                    &source.borrow().data,
                    &expanded.borrow().data
                ));
                assert!(std::sync::Arc::ptr_eq(
                    &source.borrow().data,
                    &transposed.borrow().data
                ));
                assert_eq!(transposed.borrow().shape, [2, 3, 4]);
                source
                    .borrow()
                    .set_value_at(0, Value::Int(99))
                    .expect("alias write");
                assert_eq!(transposed.borrow().value_at(0), Some(Value::Int(99)));
            });
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
#[ignore = "focused timing receipt; run explicitly with --nocapture"]
fn rank_one_projection_avoids_coordinate_allocation_timings() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("rank-one-projection-timing"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = tensor_value_kind(
            vec![Value::Int(7)],
            Some(DenseKind::I64),
            vec![1],
            Span::default(),
        )
        .expect("source tensor");
        let source = with_bridge(arena, |state| {
            let Value::Tensor(source) = source else {
                panic!("tensor")
            };
            tensor_handle(state, &source)
        });
        let mut before = Vec::new();
        let mut after = Vec::new();
        for repeat in 0..8 {
            for direct in [repeat % 2 == 0, repeat % 2 != 0] {
                let start = std::time::Instant::now();
                for _ in 0..100_000 {
                    // SAFETY: every list and tensor handle is live in this run.
                    let value = unsafe {
                        if direct {
                            tensor_get_rank1(arena, source, std::hint::black_box(0))
                        } else {
                            let coordinate = faber_rt_clif::__faber_clif_v1_list_new(arena);
                            push_cell(arena, coordinate, abi::TAG_INT as i32, 0);
                            tensor_get(arena, source, coordinate)
                        }
                    };
                    assert_eq!(std::hint::black_box(value), 7);
                }
                let ns = start.elapsed().as_nanos() / 100_000;
                if direct {
                    after.push(ns);
                } else {
                    before.push(ns);
                }
            }
        }
        eprintln!("rank-one projection ns/read before={before:?} after={after:?}");
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Exercise the bridge directly: view operators have separate JIT admission gaps, but
/// linear projections must still honor signed strides, offsets, ranks and residency.
#[test]
fn tensor_index_reads_logical_views_and_makes_device_storage_host_current() {
    // SAFETY: the test entry accepts the runtime arena, returns normally, and keeps no arena
    // handles beyond the call. It has the same C signature as the JIT's incipit.
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), tensor_index_view_entry) };
    assert_eq!(status, 0, "logical view reads and residency downloads");
}

unsafe extern "C" fn tensor_index_view_entry(arena: *const std::ffi::c_void) -> i32 {
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{
        DeviceToken, ElementRange, KernelDispatcher, ResidencyHook,
    };
    use std::cell::Cell;

    struct DownloadCount(Rc<Cell<usize>>);

    impl KernelDispatcher for DownloadCount {
        fn dispatch(
            &mut self,
            _function: radix_mir::MirFunctionId,
            _args: &mut [Value],
            _span: Span,
        ) -> Result<Option<Value>, radix_mir_values::RunnerError> {
            Ok(None)
        }

        fn make_host_current(
            &mut self,
            _token: DeviceToken,
            _range: ElementRange,
        ) -> Result<(), radix_mir_values::RunnerError> {
            self.0.set(self.0.get() + 1);
            Ok(())
        }
    }

    let arena = arena.cast::<Arena>();
    // SAFETY: run_program owns this arena throughout the callback.
    let arena_ref = unsafe { &*arena };
    install_host_tensors(
        Vec::new(),
        PathBuf::from("tensor-index-view"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    let downloads = Rc::new(Cell::new(0));
    let hook: ResidencyHook = Rc::new(RefCell::new(DownloadCount(Rc::clone(&downloads))));
    let Some(base) = TensorValue::try_contiguous_typed(
        DenseStorage::F32(vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0]),
        vec![2, 3],
    ) else {
        return 1;
    };
    base.mark_device_resident(DeviceToken(7), hook, false);
    let Some(view) = base.view(vec![2, 2], vec![3, -1], 2) else {
        return 2;
    };
    let tensor = Rc::new(RefCell::new(view));
    let handle = with_bridge(arena_ref, |state| tensor_handle(state, &tensor));
    let mut status = 0;
    for (index, expected) in (0_i64..).zip([4.0_f64, 2.0, 32.0, 16.0]) {
        // SAFETY: the arena and registered tensor are live throughout this callback.
        let bits = unsafe { tensor_index(arena, handle, index) };
        if u64::from_ne_bytes(bits.to_ne_bytes()) != expected.to_bits() {
            status = 3;
        }
    }
    if downloads.get() == 0 {
        status = 4;
    }
    // Build the unsigned boundary cells directly: source-level materialization of u64
    // literals beyond i64 has a separate admission gap, not a projection carrier gap.
    let unsigned =
        TensorValue::try_contiguous_typed(DenseStorage::U64(vec![0, 1 << 63, u64::MAX]), vec![3]);
    if let Some(unsigned) = unsigned {
        let tensor = Rc::new(RefCell::new(unsigned));
        let handle = with_bridge(arena_ref, |state| tensor_handle(state, &tensor));
        for (index, expected) in (0_i64..).zip([0_u64, 1 << 63, u64::MAX]) {
            // SAFETY: the arena and registered tensor remain live.
            let bits = unsafe { tensor_index(arena, handle, index) };
            if u64::from_ne_bytes(bits.to_ne_bytes()) != expected {
                status = 5;
            }
        }
    } else {
        status = 6;
    }
    BRIDGE.with(|bridge| drop(bridge.borrow_mut().take()));
    status
}
#[test]
fn reshape_and_strided_slice_share_storage_and_check_descriptors() {
    use radix_mir_values::Value;
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::value::TensorValue;

    let source =
        TensorValue::try_contiguous_typed(DenseStorage::I64(vec![0, 1, 2, 3, 4, 5]), vec![2, 3])
            .expect("source");
    let reshaped = reshape_tensor_view(&source, vec![3, 2]).expect("reshape");
    assert_eq!(reshaped.shape, [3, 2]);
    assert!(reshaped.set_value_at(3, Value::Int(30)).is_some());
    assert!(matches!(source.value_at(3), Some(Value::Int(30))));
    assert!(reshape_tensor_view(&source, vec![5]).is_err());

    let sliced = slice_tensor_view(
        &source,
        &[1, 0],
        &[1, 3],
        &[1, 2],
        &[false, true],
        &[true, false],
    )
    .expect("drop row axis, stride columns");
    assert_eq!(sliced.shape, [2]);
    assert!(matches!(sliced.value_at(0), Some(Value::Int(30))));
    assert!(matches!(sliced.value_at(1), Some(Value::Int(5))));
    assert!(sliced.set_value_at(1, Value::Int(50)).is_some());
    assert!(matches!(source.value_at(5), Some(Value::Int(50))));
    for (starts, ends, steps) in [
        (vec![0], vec![2, 3], vec![1, 1]),
        (vec![0, 0], vec![2, 4], vec![1, 1]),
        (vec![0, 0], vec![2, 3], vec![1, 0]),
        (vec![2, 0], vec![1, 3], vec![1, 1]),
        (vec![-1, 0], vec![2, 3], vec![1, 1]),
    ] {
        assert!(
            slice_tensor_view(
                &source,
                &starts,
                &ends,
                &steps,
                &[true, true],
                &[false, false],
            )
            .is_err()
        );
    }
}

#[test]
fn view_bridge_symbols_are_installed_once() {
    let symbols = bridge_symbols();
    for symbol in [
        device::TENSOR_RESHAPE,
        device::TENSOR_SLICE_ND,
        device::BYTE_LIST_TENSOR,
    ] {
        let entries: Vec<_> = symbols
            .iter()
            .filter(|(name, _)| *name == symbol.name)
            .collect();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].1.is_null());
    }
}

#[test]
fn record_tensor_specs_gives_narrow_float_cells_but_not_vector_fields() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
        MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
    };
    use radix_mir_values::dense::DenseStorage;
    use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let four = types.intern_index(IndexExpr::Literal(4));
    let quants_ty = types.bounded_array(i8_ty, four);
    let def = DefId(90_010);
    let block_ty = types.intern(Type::Struct(def));
    let two = types.intern_index(IndexExpr::Literal(2));
    let tensor_ty = types.intern(Type::Tensor(block_ty, two));
    let vector_def = DefId(90_011);
    let vector_ty = types.intern(Type::Vector(f16_ty, two));
    let vector_block_ty = types.intern(Type::Struct(vector_def));
    let _vector_tensor_ty = types.intern(Type::Tensor(vector_block_ty, two));
    let void = types.primitive(Primitive::Void);
    let mut interner = Interner::new();
    let scale = interner.intern("scale");
    let quants = interner.intern("quants");
    let mut context = MirValidationContext::new(&types);
    context.struct_fields.insert(
        def,
        handroll::FxHashMap::from_iter([
            (scale, MirType::semantic(f16_ty)),
            (quants, MirType::semantic(quants_ty)),
        ]),
    );
    context.struct_field_order.insert(def, vec![scale, quants]);
    let lanes = interner.intern("lanes");
    context.struct_fields.insert(
        vector_def,
        handroll::FxHashMap::from_iter([(lanes, MirType::semantic(vector_ty))]),
    );
    context.struct_field_order.insert(vector_def, vec![lanes]);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: MirType::semantic(tensor_ty),
                mode: MirParamMode::Owned,
                span: Span::default(),
            }],
            locals: vec![],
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
            return_ty: MirType::semantic(void),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, context).expect("valid f16 block MIR");
    let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
    let layout = record_layouts
        .get(&block_ty)
        .expect("f16 record tensor layout must remain registered for byte reinterpretation");
    assert_eq!(layout.size(), 6);
    let cells = record_cells
        .get(&def)
        .expect("f16 record tensor must have a host cell schema");
    assert!(matches!(
        cells.fields[0].2,
        FieldCell::Scalar(tag) if tag == abi::TAG_FLOAT32 as i32
    ));
    assert!(
        !record_cells.contains_key(&vector_def),
        "vector fields still do not have a host cell schema"
    );
    assert!(
        record_field_cell_tag(
            MirType::semantic(vector_ty),
            validated.validation().types.as_table()
        )
        .is_none(),
        "vector fields do not acquire a scalar carrier tag"
    );
    let storage = DenseStorage::from_record_bytes(
        Arc::clone(layout),
        vec![0x00, 0x3e, 2, 0xff, 3, 4, 0x00, 0xb8, 0xfe, 4, 6, 0xfd],
    )
    .expect("two packed rows build dense record storage");
    assert_eq!(storage.len(), 2);
}

#[test]
fn tensor_sum_axis_rows_bridge_computes_both_axes_in_f32() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-sum-axis-bridge"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = tensor_value_kind(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
                .into_iter()
                .map(Value::Float)
                .collect(),
            Some(DenseKind::F32),
            vec![2, 3],
            Span::default(),
        )
        .expect("f32 matrix");
        let source = with_bridge(arena, |state| {
            let Value::Tensor(source) = source else {
                panic!("tensor carrier")
            };
            tensor_handle(state, &source)
        });
        // SAFETY: the registered source and result kind are valid for this live arena.
        let columns = unsafe {
            super::tensor_rows::tensor_rows(
                arena,
                source,
                9,
                0,
                0.0,
                0,
                abi::device::DENSE_KIND_F32,
            )
        };
        with_bridge(arena, |state| {
            let columns = lookup_tensor(arena, state, columns);
            assert_eq!(columns.borrow().shape, [3]);
            assert_eq!(columns.borrow().data.kind(), Some(DenseKind::F32));
            assert_eq!(
                columns.borrow().logical_values().expect("column sums"),
                [5.0, 7.0, 9.0].map(Value::Float)
            );
        });
        // SAFETY: the same registered source and result kind are valid for this live arena.
        let rows = unsafe {
            super::tensor_rows::tensor_rows(
                arena,
                source,
                9,
                1,
                0.0,
                0,
                abi::device::DENSE_KIND_F32,
            )
        };
        with_bridge(arena, |state| {
            let rows = lookup_tensor(arena, state, rows);
            assert_eq!(rows.borrow().shape, [2]);
            assert_eq!(rows.borrow().data.kind(), Some(DenseKind::F32));
            assert_eq!(
                rows.borrow().logical_values().expect("row sums"),
                [6.0, 15.0].map(Value::Float)
            );
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn record_tensor_field_store_writes_back_owned_rows() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        use radix::module::lexer::{Interner, Span};
        use radix_mir::{
            MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
            MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        };
        use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

        let mut types = TypeTable::new();
        let integer16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let integer8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
        let four = types.intern_index(IndexExpr::Literal(4));
        let array = types.bounded_array(integer8, four);
        let def = DefId(9812);
        let record_ty = types.intern(Type::Struct(def));
        let two = types.intern_index(IndexExpr::Literal(2));
        let tensor_type = types.intern(Type::Tensor(record_ty, two));
        let void = types.primitive(Primitive::Void);
        let mut interner = Interner::new();
        let n = interner.intern("n");
        let values = interner.intern("values");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (n, MirType::semantic(integer16)),
                (values, MirType::semantic(array)),
            ]),
        );
        context.struct_field_order.insert(def, vec![n, values]);
        let function = MirFunctionId(0);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: function,
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(tensor_type),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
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
                return_ty: MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        assert!(
            record_layouts.contains_key(&record_ty),
            "record layout metadata was not resolved"
        );
        assert!(
            record_cells.contains_key(&def),
            "record cell schema was not resolved"
        );
        install_host_tensors(
            Vec::new(),
            PathBuf::from("record-tensor-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });

        let bytes = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row0 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row1 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            for byte in [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7, 8] {
                push_cell(arena, bytes, abi::TAG_INT as i32, byte);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            push_cell(arena, row0, abi::TAG_INT as i32, 0);
            push_cell(arena, row1, abi::TAG_INT as i32, 1);
            let tensor = tensor_from_record_bytes(arena, bytes, shape, i64::from(record_ty.0));
            assert_ne!(tensor, 0);
            let record_handle = tensor_get(arena, tensor, row1);
            let record = record_handle as *mut faber_rt_clif::Record;
            let name = text_cell(b"n") as *const u8;
            faber_rt_clif::__faber_clif_v1_record_set(
                arena,
                record,
                0,
                name,
                abi::TAG_INT as i32,
                99,
            );
            tensor_set(arena, tensor, row1, abi::TAG_STRUCT as i32, record_handle);
            let updated = tensor_get(arena, tensor, row1) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, updated, 0),
                99
            );
            let array_bits = faber_rt_clif::__faber_clif_v1_record_get(arena, updated, 1);
            let array_values = list_cells(arena, array_bits as *mut List)
                .into_iter()
                .map(|(_, bits)| bits)
                .collect::<Vec<_>>();
            assert_eq!(array_values, [5, 6, 7, 8]);
            let untouched = tensor_get(arena, tensor, row0) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, untouched, 0),
                1
            );

            let short = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for byte in [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7] {
                push_cell(arena, short, abi::TAG_INT as i32, byte);
            }
            assert_eq!(
                tensor_from_record_bytes(arena, short, shape, i64::from(record_ty.0)),
                0
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn record_tensor_with_f16_field_roundtrips_binary32_cell() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        use radix::module::lexer::{Interner, Span};
        use radix_mir::{
            MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
            MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        };
        use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

        let mut types = TypeTable::new();
        let fractus16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
        let integer16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let two = types.intern_index(IndexExpr::Literal(2));
        let array_ty = types.bounded_array(integer16, two);
        let def = DefId(9813);
        let record_ty = types.intern(Type::Struct(def));
        let tensor_type = types.intern(Type::Tensor(record_ty, two));
        let void = types.primitive(Primitive::Void);
        let mut interner = Interner::new();
        let scale = interner.intern("scale");
        let n = interner.intern("n");
        let values = interner.intern("values");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (scale, MirType::semantic(fractus16)),
                (n, MirType::semantic(integer16)),
                (values, MirType::semantic(array_ty)),
            ]),
        );
        context
            .struct_field_order
            .insert(def, vec![scale, n, values]);
        let function = MirFunctionId(0);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: function,
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(tensor_type),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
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
                return_ty: MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        assert!(
            record_layouts.contains_key(&record_ty),
            "f16-field record layout was dropped"
        );
        assert!(
            record_cells
                .get(&def)
                .is_some_and(|spec| matches!(spec.fields[0].2, FieldCell::Scalar(tag) if tag == abi::TAG_FLOAT32 as i32)),
            "f16 fields use the binary32 host cell carrier"
        );
        install_host_tensors(
            Vec::new(),
            PathBuf::from("record-tensor-f16-field-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });
        // Packed rows of { scale: f16, n: i16, values: i16[2] }.
        let bytes = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            for byte in [0x00, 0x3C, 7, 0, 3, 0, 4, 0, 0x00, 0x40, 9, 0, 5, 0, 6, 0] {
                push_cell(arena, bytes, abi::TAG_INT as i32, byte);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            let tensor = tensor_from_record_bytes(arena, bytes, shape, i64::from(record_ty.0));
            assert_ne!(tensor, 0, "record layout must decode raw rows");
            let flat = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for (scale, n) in [(1.1_f64, 7), (2.0_f64, 9)] {
                let record = faber_rt_clif::__faber_clif_v1_record_new(
                    arena,
                    text_cell(b"Row") as *const u8,
                    0,
                );
                faber_rt_clif::__faber_clif_v1_record_set(
                    arena,
                    record,
                    0,
                    text_cell(b"scale") as *const u8,
                    abi::TAG_FLOAT32 as i32,
                    i64::from_ne_bytes(scale.to_bits().to_ne_bytes()),
                );
                faber_rt_clif::__faber_clif_v1_record_set(
                    arena,
                    record,
                    1,
                    text_cell(b"n") as *const u8,
                    abi::TAG_INT as i32,
                    n,
                );
                let values = faber_rt_clif::__faber_clif_v1_list_new(arena);
                push_cell(arena, values, abi::TAG_INT as i32, n - 4);
                push_cell(arena, values, abi::TAG_INT as i32, n - 3);
                faber_rt_clif::__faber_clif_v1_record_set(
                    arena,
                    record,
                    2,
                    text_cell(b"values") as *const u8,
                    abi::TAG_LIST as i32,
                    values as i64,
                );
                push_cell(arena, flat, abi::TAG_STRUCT as i32, record as i64);
            }
            let from_flat = tensor_from_flat_record(arena, flat, shape, i64::from(record_ty.0));
            assert_ne!(from_flat, 0);
            let short_shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
            push_cell(arena, short_shape, abi::TAG_INT as i32, 1);
            assert_eq!(
                tensor_from_flat_record(arena, flat, short_shape, i64::from(record_ty.0)),
                0
            );
            with_bridge(arena, |state| assert_eq!(state.flat_failure, Some((1, 2))));
            let first_index = faber_rt_clif::__faber_clif_v1_list_new(arena);
            push_cell(arena, first_index, abi::TAG_INT as i32, 0);
            let first_record =
                tensor_get(arena, from_flat, first_index) as *mut faber_rt_clif::Record;
            // 1.1 is not representable in f16: the row storage must round it.
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, first_record, 0),
                i64::from_ne_bytes(1.099609375_f64.to_bits().to_ne_bytes())
            );
            let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
            push_cell(arena, index, abi::TAG_INT as i32, 1);
            let flat_record = tensor_get(arena, from_flat, index) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, flat_record, 0),
                i64::from_ne_bytes(2.0_f64.to_bits().to_ne_bytes())
            );
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, flat_record, 1),
                9
            );
            let array =
                faber_rt_clif::__faber_clif_v1_record_get(arena, flat_record, 2) as *mut List;
            assert_eq!(
                list_cells(arena, array),
                vec![(abi::TAG_INT as i32, 5), (abi::TAG_INT as i32, 6)]
            );
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, from_flat);
                assert_eq!(tensor.borrow().data.record_def(), Some(def));
            });
            let record_handle = tensor_get(arena, tensor, index);
            let record = record_handle as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, record, 0),
                i64::from_ne_bytes(2.0_f64.to_bits().to_ne_bytes())
            );
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, record, 1),
                9
            );
            faber_rt_clif::__faber_clif_v1_record_set(
                arena,
                record,
                0,
                text_cell(b"scale") as *const u8,
                abi::TAG_FLOAT32 as i32,
                i64::from_ne_bytes(3.5_f64.to_bits().to_ne_bytes()),
            );
            tensor_set(arena, tensor, index, abi::TAG_STRUCT as i32, record_handle);
            let roundtripped = tensor_get(arena, tensor, index) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, roundtripped, 0),
                i64::from_ne_bytes(3.5_f64.to_bits().to_ne_bytes())
            );
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, roundtripped, 1),
                9
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Exercise the previously supported floating lift operators without front-end/JIT or console
/// costs hiding a per-cell dispatch regression. Fresh bridge registries keep reclamation out of
/// the measurement; each sample is one operation over the same dense input.
#[test]
#[ignore = "paired host tensor throughput probe"]
fn floating_lift_throughput() {
    // SAFETY: the test entry has the runtime's arena-taking C ABI and returns normally.
    assert_eq!(
        unsafe { faber_rt_clif::run_program(Vec::new(), measure_floating_lifts) },
        0
    );
}

unsafe extern "C" fn measure_floating_lifts(arena: *const std::ffi::c_void) -> i32 {
    const COUNT: usize = 65_536;
    // SAFETY: run_program keeps its arena live throughout this callback.
    let arena = unsafe { &*arena.cast::<Arena>() };
    for op in [0, 1, 2, 3] {
        let mut samples = Vec::new();
        for sample in 0..12 {
            install_host_tensors(
                Vec::new(),
                PathBuf::from("floating-lift-throughput"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::default(),
                    pack: None,
                },
            );
            let value = tensor_value_filled(
                Value::Float(6.0),
                Some(DenseKind::F64),
                COUNT,
                vec![i64::try_from(COUNT).expect("extent")],
                Span::default(),
            )
            .expect("source tensor");
            let Value::Tensor(tensor) = value else {
                panic!("tensor carrier");
            };
            let handle = with_bridge(arena, |state| tensor_handle(state, &tensor));
            let start = std::time::Instant::now();
            // SAFETY: the arena and input tensor stay live for this operation.
            let result = unsafe {
                tensor_lift(
                    arena,
                    op,
                    i32::try_from(abi::TAG_TENSOR).expect("tensor tag"),
                    handle,
                    i32::try_from(abi::TAG_FLOAT).expect("float tag"),
                    i64::from_ne_bytes(3.0_f64.to_bits().to_ne_bytes()),
                    abi::device::DENSE_KIND_F64,
                )
            };
            let elapsed = start.elapsed().as_nanos();
            with_bridge(arena, |state| {
                let result = lookup_tensor(arena, state, result);
                let result = result.borrow();
                let expected = [9.0, 3.0, 18.0, 2.0][usize::try_from(op).expect("operator")];
                assert_eq!(result.value_at(COUNT - 1), Some(Value::Float(expected)));
            });
            BRIDGE.with(|bridge| bridge.borrow_mut().take());
            if sample > 1 {
                samples.push(elapsed);
            }
        }
        samples.sort_unstable();
        eprintln!(
            "LIFT_TIMING {}",
            serde_json::json!({"op": op, "cells": COUNT, "median_ns": samples[samples.len() / 2]}),
        );
    }
    0
}
