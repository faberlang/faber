use super::*;
use crate::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocal, MirParam,
    MirRuntimeCall, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirValue, MirValueId,
};
use radix_lexer::{Interner, Span};
use radix_types::{AppliedArg, IndexExpr, Primitive, TypeTable};

#[test]
fn class_param_use_strips_dead_fields_and_separates_tensors_from_uniforms() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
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
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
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

#[test]
fn applied_class_field_lookup_resolves_each_size_application_without_touching_declaration_metadata()
{
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);

    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let n_param = interner.intern("N");
    let data = interner.intern("data");
    let meta = interner.intern("meta");
    let shape_param = types.intern_index(IndexExpr::Param(n_param));
    let element_param = types.intern(Type::Param(t_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(element_param, shape_param));
    let meta_declared = MirType::semantic(element_param);

    let def_id = DefId(7);
    let struct_ty = types.intern(Type::Struct(def_id));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape_2_3 = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let shape_4 = types.intern_index(IndexExpr::Literal(4));
    let f32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(f32_ty), AppliedArg::Size(shape_2_3)],
    ));
    let i32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(i32_ty), AppliedArg::Size(shape_4)],
    ));
    let alias_over_f32_app = types.intern(Type::Alias(DefId(8), f32_app));
    // Neither concrete tensor has been interned by creating the applications.
    assert!(types.find_equal(&Type::Tensor(f32_ty, shape_2_3)).is_none());
    assert!(types.find_equal(&Type::Tensor(i32_ty, shape_4)).is_none());
    let params = FxHashMap::from_iter([(def_id, vec![t_param, n_param])]);
    let fields = FxHashMap::from_iter([(
        def_id,
        FxHashMap::from_iter([(data, declared_data), (meta, meta_declared)]),
    )]);
    materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");
    let f32_data = MirType::semantic(types.find_equal(&Type::Tensor(f32_ty, shape_2_3)).unwrap());
    let i32_data = MirType::semantic(types.find_equal(&Type::Tensor(i32_ty, shape_4)).unwrap());

    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation
        .struct_field_order
        .insert(def_id, vec![data, meta]);
    validation.struct_fields = fields;

    // Resolution peels aliases and the applied base; a plain struct carries no arguments.
    let f32_class = applied_class_of_type(MirType::semantic(f32_app), &validation)
        .expect("application resolves");
    assert_eq!(f32_class.def_id, def_id);
    assert_eq!(
        f32_class.args,
        Some(&[AppliedArg::Type(f32_ty), AppliedArg::Size(shape_2_3)][..])
    );
    let alias_class = applied_class_of_type(MirType::semantic(alias_over_f32_app), &validation)
        .expect("alias resolves");
    assert_eq!(alias_class.def_id, def_id);
    assert_eq!(alias_class.args, f32_class.args);
    let plain = applied_class_of_type(MirType::semantic(struct_ty), &validation)
        .expect("plain struct resolves");
    assert_eq!(plain.def_id, def_id);
    assert_eq!(plain.args, None);
    assert!(applied_class_of_type(MirType::semantic(f32_ty), &validation).is_none());
    // An argument-free class returns declared types unchanged.
    assert_eq!(
        applied_class_field_type(plain, data, &validation),
        Some(declared_data)
    );
    assert_eq!(
        applied_class_field_types(plain, &validation),
        Some(vec![(data, declared_data), (meta, meta_declared)])
    );

    // Two different size applications resolve their own concrete field types, in declaration order.
    let expected_f32 = vec![(data, f32_data), (meta, MirType::semantic(f32_ty))];
    let expected_i32 = vec![(data, i32_data), (meta, MirType::semantic(i32_ty))];
    assert_eq!(
        applied_class_field_types(f32_class, &validation),
        Some(expected_f32.clone())
    );
    let i32_class = applied_class_of_type(MirType::semantic(i32_app), &validation)
        .expect("second application resolves");
    assert_eq!(
        applied_class_field_types(i32_class, &validation),
        Some(expected_i32.clone())
    );
    // Re-querying the first application after the second still yields the first application's
    // types: the declaration-wide metadata was never overwritten.
    assert_eq!(
        applied_class_field_type(f32_class, data, &validation),
        Some(f32_data)
    );
    assert_eq!(
        applied_class_field_types(f32_class, &validation),
        Some(expected_f32)
    );
    assert_eq!(
        validation
            .struct_fields
            .get(&def_id)
            .and_then(|f| f.get(&data))
            .copied(),
        Some(declared_data)
    );
    assert_eq!(
        validation.struct_field_order.get(&def_id),
        Some(&vec![data, meta])
    );
}

#[test]
fn applied_class_field_lookup_fails_closed_on_unusable_application_metadata() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let mut interner = Interner::new();
    let data = interner.intern("data");

    // A missing struct_type_params row for an applied base fails closed.
    let bare_def = DefId(9);
    let bare_struct = types.intern(Type::Struct(bare_def));
    let bare_app = types.intern(Type::Applied(bare_struct, vec![AppliedArg::Type(f32_ty)]));
    // An argument count that disagrees with the declaration fails closed.
    let mismatch_def = DefId(10);
    let mismatch_struct = types.intern(Type::Struct(mismatch_def));
    let t_param = interner.intern("T");
    let extra_param = interner.intern("U");
    let mismatch_app = types.intern(Type::Applied(
        mismatch_struct,
        vec![AppliedArg::Type(f32_ty)],
    ));

    let params = FxHashMap::from_iter([(mismatch_def, vec![t_param, extra_param])]);
    let fields = FxHashMap::from_iter([
        (
            bare_def,
            FxHashMap::from_iter([(data, MirType::semantic(f32_ty))]),
        ),
        (
            mismatch_def,
            FxHashMap::from_iter([(data, MirType::semantic(f32_ty))]),
        ),
    ]);
    let count = types.type_count();
    materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");
    assert_eq!(types.type_count(), count);
    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation.struct_fields = fields;
    for def_id in [bare_def, mismatch_def] {
        validation.struct_field_order.insert(def_id, vec![data]);
    }

    let bare_class =
        applied_class_of_type(MirType::semantic(bare_app), &validation).expect("resolves");
    assert!(applied_class_field_type(bare_class, data, &validation).is_none());
    assert!(applied_class_field_types(bare_class, &validation).is_none());
    let mismatch_class =
        applied_class_of_type(MirType::semantic(mismatch_app), &validation).expect("resolves");
    assert!(applied_class_field_type(mismatch_class, data, &validation).is_none());
}

#[test]
fn materialize_applied_class_fields_processes_nested_generic_field_applications() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);

    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let n_param = interner.intern("N");
    let data = interner.intern("data");
    let tag = interner.intern("tag");
    let leaf = interner.intern("leaf");
    let mid = interner.intern("mid");
    let twin = interner.intern("twin");
    let scale = interner.intern("scale");

    // leaf<T, N> { data: tensor<T, N>, tag: T }
    let leaf_def = DefId(21);
    let mid_def = DefId(22);
    let outer_def = DefId(23);
    let leaf_struct = types.intern(Type::Struct(leaf_def));
    let mid_struct = types.intern(Type::Struct(mid_def));
    let outer_struct = types.intern(Type::Struct(outer_def));
    let element_param = types.intern(Type::Param(t_param));
    let shape_param = types.intern_index(IndexExpr::Param(n_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(element_param, shape_param));
    let declared_tag = MirType::semantic(element_param);

    // mid<T> { leaf: Leaf<T, 3> }
    let three = types.intern_index(IndexExpr::Literal(3));
    let declared_leaf = MirType::semantic(types.intern(Type::Applied(
        leaf_struct,
        vec![AppliedArg::Type(element_param), AppliedArg::Size(three)],
    )));

    // outer<T> { mid: Mid<T>, twin: Mid<T>, scale: T }; two fields share the nested type.
    let declared_mid = MirType::semantic(types.intern(Type::Applied(
        mid_struct,
        vec![AppliedArg::Type(element_param)],
    )));
    let declared_scale = MirType::semantic(element_param);

    let outer_f32_app = types.intern(Type::Applied(outer_struct, vec![AppliedArg::Type(f32_ty)]));
    let outer_i32_app = types.intern(Type::Applied(outer_struct, vec![AppliedArg::Type(i32_ty)]));

    // Only the outer applications exist before materialization.
    let mid_f32 = Type::Applied(mid_struct, vec![AppliedArg::Type(f32_ty)]);
    let mid_i32 = Type::Applied(mid_struct, vec![AppliedArg::Type(i32_ty)]);
    let leaf_f32 = Type::Applied(
        leaf_struct,
        vec![AppliedArg::Type(f32_ty), AppliedArg::Size(three)],
    );
    assert!(types.find_equal(&mid_f32).is_none());
    assert!(types.find_equal(&leaf_f32).is_none());
    assert!(types.find_equal(&Type::Tensor(f32_ty, three)).is_none());

    let params = FxHashMap::from_iter([
        (leaf_def, vec![t_param, n_param]),
        (mid_def, vec![t_param]),
        (outer_def, vec![t_param]),
    ]);
    let fields = FxHashMap::from_iter([
        (
            leaf_def,
            FxHashMap::from_iter([(data, declared_data), (tag, declared_tag)]),
        ),
        (mid_def, FxHashMap::from_iter([(leaf, declared_leaf)])),
        (
            outer_def,
            FxHashMap::from_iter([
                (mid, declared_mid),
                (twin, declared_mid),
                (scale, declared_scale),
            ]),
        ),
    ]);
    materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");

    let mid_f32_ty = types
        .find_equal(&mid_f32)
        .expect("nested mid application interned");
    let mid_i32_ty = types
        .find_equal(&mid_i32)
        .expect("nested i32 mid application interned");
    let leaf_f32_ty = types
        .find_equal(&leaf_f32)
        .expect("nested leaf application interned");
    let leaf_i32 = Type::Applied(
        leaf_struct,
        vec![AppliedArg::Type(i32_ty), AppliedArg::Size(three)],
    );
    let leaf_i32_ty = types
        .find_equal(&leaf_i32)
        .expect("nested i32 leaf application interned");
    let tensor_f32_3 = MirType::semantic(
        types
            .find_equal(&Type::Tensor(f32_ty, three))
            .expect("leaf tensor interned"),
    );
    let tensor_i32_3 = MirType::semantic(
        types
            .find_equal(&Type::Tensor(i32_ty, three))
            .expect("i32 leaf tensor interned"),
    );

    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation
        .struct_field_order
        .insert(leaf_def, vec![data, tag]);
    validation.struct_field_order.insert(mid_def, vec![leaf]);
    validation
        .struct_field_order
        .insert(outer_def, vec![mid, twin, scale]);
    validation.struct_fields = fields;

    // The outer application resolves its fields to the interned nested applications.
    let outer_class =
        applied_class_of_type(MirType::semantic(outer_f32_app), &validation).expect("resolves");
    assert_eq!(
        applied_class_field_types(outer_class, &validation),
        Some(vec![
            (mid, MirType::semantic(mid_f32_ty)),
            (twin, MirType::semantic(mid_f32_ty)),
            (scale, MirType::semantic(f32_ty)),
        ])
    );

    // The mid application created by the outer substitution resolves its own leaf field.
    let mid_class =
        applied_class_of_type(MirType::semantic(mid_f32_ty), &validation).expect("resolves");
    assert_eq!(
        applied_class_field_type(mid_class, leaf, &validation),
        Some(MirType::semantic(leaf_f32_ty))
    );

    // The leaf application created one level deeper resolves its own concrete field types:
    // materialization reaches the applications its own substitutions created.
    let leaf_class =
        applied_class_of_type(MirType::semantic(leaf_f32_ty), &validation).expect("resolves");
    assert_eq!(
        applied_class_field_types(leaf_class, &validation),
        Some(vec![(data, tensor_f32_3), (tag, MirType::semantic(f32_ty))])
    );

    // The i32 chain materializes independently and leaves the declarations generic.
    let mid_i32_class =
        applied_class_of_type(MirType::semantic(mid_i32_ty), &validation).expect("resolves");
    assert_eq!(
        applied_class_field_type(mid_i32_class, leaf, &validation),
        Some(MirType::semantic(leaf_i32_ty))
    );
    let leaf_i32_class =
        applied_class_of_type(MirType::semantic(leaf_i32_ty), &validation).expect("resolves");
    assert_eq!(
        applied_class_field_type(leaf_i32_class, data, &validation),
        Some(tensor_i32_3)
    );
    assert_eq!(
        validation
            .struct_fields
            .get(&leaf_def)
            .and_then(|f| f.get(&data))
            .copied(),
        Some(declared_data)
    );
    assert_eq!(
        validation
            .struct_fields
            .get(&mid_def)
            .and_then(|f| f.get(&leaf))
            .copied(),
        Some(declared_leaf)
    );
    assert_eq!(
        validation
            .struct_fields
            .get(&outer_def)
            .and_then(|f| f.get(&mid))
            .copied(),
        Some(declared_mid)
    );
}

#[test]
fn resource_tensor_type_returns_instantiated_field_types_for_applied_class_params() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);

    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let n_param = interner.intern("N");
    let data = interner.intern("data");
    let shape_param = types.intern_index(IndexExpr::Param(n_param));
    let element_param = types.intern(Type::Param(t_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(element_param, shape_param));

    let def_id = DefId(11);
    let struct_ty = types.intern(Type::Struct(def_id));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape_2_3 = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let shape_4 = types.intern_index(IndexExpr::Literal(4));
    let f32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(f32_ty), AppliedArg::Size(shape_2_3)],
    ));
    let i32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(i32_ty), AppliedArg::Size(shape_4)],
    ));
    let f32_data = MirType::semantic(types.tensor_with_shape(f32_ty, shape_2_3));
    let i32_data = MirType::semantic(types.tensor_with_shape(i32_ty, shape_4));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));

    let mut validation = MirValidationContext::new(&types);
    validation
        .struct_type_params
        .insert(def_id, vec![t_param, n_param]);
    validation.struct_field_order.insert(def_id, vec![data]);
    let mut fields = FxHashMap::default();
    fields.insert(data, declared_data);
    validation.struct_fields.insert(def_id, fields);

    let span = Span::default();
    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: MirType::semantic(f32_app),
        mode: MirParamMode::MutRef,
        span,
    };
    let second_param = MirParam {
        local: MirLocalId(1),
        name: None,
        ty: MirType::semantic(i32_app),
        mode: MirParamMode::MutRef,
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param, second_param],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: vacuum_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Each application resolves its own concrete field tensor type.
    assert_eq!(
        resource_tensor_type(Some(MirLocalId(0)), Some(data), &function, &validation),
        Some(f32_data)
    );
    assert_eq!(
        resource_tensor_type(Some(MirLocalId(1)), Some(data), &function, &validation),
        Some(i32_data)
    );
    // A whole-parameter query still returns the parameter's own type unchanged.
    assert_eq!(
        resource_tensor_type(Some(MirLocalId(0)), None, &function, &validation),
        Some(MirType::semantic(f32_app))
    );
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
        is_arena: false,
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
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    let struct_def = DefId(101);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let vacuum_ty = types.primitive(Primitive::Void);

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
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    let struct_def = DefId(103);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let vacuum_ty = types.primitive(Primitive::Void);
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

#[test]
fn materialize_applied_class_fields_refuses_a_recursive_generic_field_graph() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let next = interner.intern("next");

    // rec<T> { next: rec<iuncta<T, T>> }: every substitution interns a structurally larger
    // application of the same genus, so the fixed-point closure never empties.
    let rec_def = DefId(31);
    let rec_struct = types.intern(Type::Struct(rec_def));
    let element_param = types.intern(Type::Param(t_param));
    let pair_param = types.intern(Type::Tuple(vec![element_param, element_param]));
    let declared_next = MirType::semantic(types.intern(Type::Applied(
        rec_struct,
        vec![AppliedArg::Type(pair_param)],
    )));

    let concrete_pair = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    types.intern(Type::Applied(
        rec_struct,
        vec![AppliedArg::Type(concrete_pair)],
    ));

    let params = FxHashMap::from_iter([(rec_def, vec![t_param])]);
    let fields = FxHashMap::from_iter([(rec_def, FxHashMap::from_iter([(next, declared_next)]))]);

    let error = materialize_applied_class_fields(&mut types, &params, &fields)
        .expect_err("a recursive applied-class field graph must be refused, not looped");
    assert_eq!(error.limit, MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH);
    assert_eq!(error.application.0, rec_def);
    assert_eq!(
        error.issue(),
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
}

#[test]
fn materialize_applied_class_fields_refuses_branching_recursive_fields() {
    let mut types = TypeTable::new();
    let a = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let b = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let mut interner = Interner::new();
    let t = interner.intern("T");
    let left = interner.intern("left");
    let right = interner.intern("right");
    let def = DefId(34);
    let base = types.intern(Type::Struct(def));
    let param = types.intern(Type::Param(t));
    let left_pair = types.intern(Type::Tuple(vec![param, a]));
    let right_pair = types.intern(Type::Tuple(vec![param, b]));
    let left_ty =
        MirType::semantic(types.intern(Type::Applied(base, vec![AppliedArg::Type(left_pair)])));
    let right_ty =
        MirType::semantic(types.intern(Type::Applied(base, vec![AppliedArg::Type(right_pair)])));
    types.intern(Type::Applied(base, vec![AppliedArg::Type(a)]));
    let params = FxHashMap::from_iter([(def, vec![t])]);
    let fields = FxHashMap::from_iter([(
        def,
        FxHashMap::from_iter([(left, left_ty), (right, right_ty)]),
    )]);

    let error = materialize_applied_class_fields(&mut types, &params, &fields)
        .expect_err("branching recursive fields must reach the depth guard");
    assert_eq!(error.limit, MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH);
    assert_eq!(error.application.0, def);
    assert_eq!(
        error.issue(),
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
    assert!(
        types.types().len() < 1000,
        "depth-first traversal must bound expansion breadth"
    );
}

#[test]
fn materialize_applied_class_fields_refuses_a_mutually_recursive_field_graph() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let left = interner.intern("left");
    let right = interner.intern("right");

    // left<T> { left: right<iuncta<T, T>> } and right<T> { right: left<iuncta<T, T>> }:
    // the two genera grow through each other, so neither closure terminates on its own.
    let left_def = DefId(32);
    let right_def = DefId(33);
    let left_struct = types.intern(Type::Struct(left_def));
    let right_struct = types.intern(Type::Struct(right_def));
    let element_param = types.intern(Type::Param(t_param));
    let pair_param = types.intern(Type::Tuple(vec![element_param, element_param]));
    let declared_left_field = MirType::semantic(types.intern(Type::Applied(
        right_struct,
        vec![AppliedArg::Type(pair_param)],
    )));
    let declared_right_field = MirType::semantic(types.intern(Type::Applied(
        left_struct,
        vec![AppliedArg::Type(pair_param)],
    )));

    let concrete_pair = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    types.intern(Type::Applied(
        left_struct,
        vec![AppliedArg::Type(concrete_pair)],
    ));

    let params = FxHashMap::from_iter([(left_def, vec![t_param]), (right_def, vec![t_param])]);
    let fields = FxHashMap::from_iter([
        (
            left_def,
            FxHashMap::from_iter([(left, declared_left_field)]),
        ),
        (
            right_def,
            FxHashMap::from_iter([(right, declared_right_field)]),
        ),
    ]);

    let error = materialize_applied_class_fields(&mut types, &params, &fields)
        .expect_err("a mutually recursive applied-class field graph must be refused, not looped");
    assert_eq!(error.limit, MAX_APPLIED_CLASS_FIELD_SUBSTITUTION_DEPTH);
    assert_eq!(
        error.issue(),
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
}

#[test]
fn materialize_applied_class_fields_accepts_more_than_64_distinct_applications() {
    let mut types = TypeTable::new();
    for n in 0..200 {
        let base = types.intern(Type::Struct(DefId(1000 + n as u32)));
        types.intern(Type::Applied(base, vec![]));
        if n == 0 {
            let alias = types.intern(Type::Alias(DefId(2000), base));
            types.intern(Type::Applied(alias, vec![]));
        }
    }
    materialize_applied_class_fields(&mut types, &FxHashMap::default(), &FxHashMap::default())
        .expect("200 finite distinct applications are not a growing substitution lineage");
}

#[test]
fn class_param_use_tracks_instantiated_fields_of_specialized_params() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);

    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let n_param = interner.intern("N");
    let data = interner.intern("data");
    let meta = interner.intern("meta");
    let spare = interner.intern("spare");
    let shape_param = types.intern_index(IndexExpr::Param(n_param));
    let element_param = types.intern(Type::Param(t_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(element_param, shape_param));

    let def_id = DefId(7);
    let struct_ty = types.intern(Type::Struct(def_id));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape_2_3 = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let shape_4 = types.intern_index(IndexExpr::Literal(4));
    let f32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(f32_ty), AppliedArg::Size(shape_2_3)],
    ));
    let i32_app = types.intern(Type::Applied(
        struct_ty,
        vec![AppliedArg::Type(i32_ty), AppliedArg::Size(shape_4)],
    ));
    let params = FxHashMap::from_iter([(def_id, vec![t_param, n_param])]);
    let fields = FxHashMap::from_iter([(
        def_id,
        FxHashMap::from_iter([
            (data, declared_data),
            (meta, MirType::semantic(element_param)),
            (spare, MirType::semantic(element_param)),
        ]),
    )]);
    materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");
    let f32_data = MirType::semantic(types.find_equal(&Type::Tensor(f32_ty, shape_2_3)).unwrap());
    let i32_data = MirType::semantic(types.find_equal(&Type::Tensor(i32_ty, shape_4)).unwrap());
    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation
        .struct_field_order
        .insert(def_id, vec![data, meta, spare]);
    validation.struct_fields = fields;
    let mut muts = FxHashSet::default();
    muts.insert(data);
    validation.mutable_struct_fields.insert(def_id, muts);

    // One body, two specialized parameters: the writable `Class<f32, (2,3)>` reads its scalar
    // and writes its tensor, the read-only `Class<i32, 4>` reads both. `spare` is dead in both,
    // and field identity and order are the declaration's while the types are each application's.
    let span = Span::default();
    let f32_local = MirLocalId(0);
    let i32_local = MirLocalId(1);
    let read_local = MirLocalId(2);
    let elem = |local: MirLocalId, field| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections: vec![
                MirProjection::Field(field),
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
            ],
        })
    };
    let scalar_of = |local: MirLocalId, field| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections: vec![MirProjection::Field(field)],
        })
    };
    let assign = |place: MirPlace, value: MirOperand, ty: MirType| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(value),
                ty,
                span,
            },
        },
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: f32_local,
                name: None,
                ty: MirType::semantic(f32_app),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: i32_local,
                name: None,
                ty: MirType::semantic(i32_app),
                mode: MirParamMode::Ref,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: f32_local,
                name: None,
                ty: MirType::semantic(f32_app),
                mutable: false,
                span,
            },
            MirLocal {
                id: i32_local,
                name: None,
                ty: MirType::semantic(i32_app),
                mutable: false,
                span,
            },
            MirLocal {
                id: read_local,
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
                assign(
                    MirPlace {
                        base: MirPlaceBase::Local(f32_local),
                        projections: vec![
                            MirProjection::Field(data),
                            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                        ],
                    },
                    elem(f32_local, data),
                    MirType::semantic(f32_ty),
                ),
                assign(
                    MirPlace::local(read_local),
                    scalar_of(f32_local, meta),
                    MirType::semantic(f32_ty),
                ),
                assign(
                    MirPlace::local(read_local),
                    elem(i32_local, data),
                    MirType::semantic(i32_ty),
                ),
                assign(
                    MirPlace::local(read_local),
                    scalar_of(i32_local, meta),
                    MirType::semantic(i32_ty),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let uses = collect_class_param_uses(&function, &validation);
    let f32_use = uses.get(&f32_local).expect("specialized f32 param tracked");
    assert_eq!(f32_use.struct_def, def_id);
    assert_eq!(f32_use.uniform_fields, vec![meta]);
    assert_eq!(f32_use.tensor_fields.len(), 1);
    assert_eq!(f32_use.tensor_fields[0].field, data);
    assert_eq!(f32_use.tensor_fields[0].ty, f32_data);
    assert!(f32_use.tensor_fields[0].declared_mutable);
    assert!(f32_use.tensor_fields[0].writable);
    assert!(f32_use.tensor_fields[0].written_in_body);
    assert!(!f32_use.used_fields.contains(&spare));

    let i32_use = uses.get(&i32_local).expect("specialized i32 param tracked");
    assert_eq!(i32_use.struct_def, def_id);
    assert_eq!(i32_use.uniform_fields, vec![meta]);
    assert_eq!(i32_use.tensor_fields.len(), 1);
    assert_eq!(i32_use.tensor_fields[0].field, data);
    assert_eq!(i32_use.tensor_fields[0].ty, i32_data);
    assert!(!i32_use.tensor_fields[0].writable);
    assert!(!i32_use.tensor_fields[0].written_in_body);
}

#[test]
fn materialize_applied_class_fields_accepts_long_distinct_struct_lineage() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let t = interner.intern("T");
    let next = interner.intern("next");
    let param = types.intern(Type::Param(t));
    let nested = types.intern(Type::Array(param));
    let scalar = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut params = FxHashMap::default();
    let mut fields = FxHashMap::default();
    for i in 0..70 {
        let def = DefId(10000 + i);
        params.insert(def, vec![t]);
        if i < 69 {
            let base = types.intern(Type::Struct(DefId(10001 + i)));
            let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(nested)]));
            fields.insert(
                def,
                FxHashMap::from_iter([(next, MirType::semantic(applied))]),
            );
        }
    }
    let base = types.intern(Type::Struct(DefId(10000)));
    types.intern(Type::Applied(base, vec![AppliedArg::Type(scalar)]));
    materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("a finite chain of distinct genera must materialize");
    let mut expected = scalar;
    for _ in 0..69 {
        expected = types.intern(Type::Array(expected));
    }
    assert!(types.types().iter().any(|ty| matches!(ty,
        Type::Applied(base, args) if matches!(types.get(*base), Type::Struct(DefId(10069)))
            && args == &vec![AppliedArg::Type(expected)]
    )));
}
