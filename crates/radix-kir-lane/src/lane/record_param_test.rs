use super::record_param;
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_mir::abi::MirClassResourceOrigin;
use radix_mir::{
    MirInterner, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirType, MirValidationContext,
};
use radix_types::{AppliedArg, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn applied_class_record_param_uses_instantiated_uniform_fields() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let t = interner.intern("T");
    let d = interner.intern("D");
    let data = interner.intern("data");
    let scale = interner.intern("scale");
    let dead = interner.intern("dead");
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let param = types.intern(Type::Param(t));
    let shape = types.intern_index(IndexExpr::Param(d));
    let tensor = types.tensor_with_shape(f32_id, shape);
    let def = DefId(917);
    let base = types.intern(Type::Struct(def));
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let a = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Type(f32_id), AppliedArg::Size(four)],
    ));
    let b = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Type(i32_id), AppliedArg::Size(eight)],
    ));
    let params = handroll::FxHashMap::from_iter([(def, vec![t, d])]);
    let fields = handroll::FxHashMap::from_iter([(
        def,
        handroll::FxHashMap::from_iter([
            (data, MirType::semantic(tensor)),
            (scale, MirType::semantic(param)),
            (dead, MirType::semantic(f32_id)),
        ]),
    )]);
    radix_mir::class_param::materialize_applied_class_fields(&mut types, &params, &fields).unwrap();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context.struct_type_params = params;
    context.struct_fields = fields;
    context
        .struct_field_order
        .insert(def, vec![data, scale, dead]);
    let resource = |ty| MirKernelResource {
        group: 0,
        binding: 0,
        kind: MirKernelResourceKind::StructParam { size_bytes: 4 },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: MirType::semantic(ty),
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: Some(MirClassResourceOrigin::UniformFields(vec![scale])),
    };
    for (app, expected) in [(a, f32_id), (b, i32_id)] {
        let (param, record) = record_param(&context, &resource(app)).unwrap();
        assert_eq!(record.fields.len(), 1);
        assert_eq!(record.fields[0].path, vec![scale]);
        assert_eq!(record.fields[0].ty, MirType::semantic(expected));
        let radix_kir::Param::Scalar {
            ty: radix_kir::Type::Record(layout),
            ..
        } = param
        else {
            panic!("expected packed record")
        };
        assert_eq!(layout.fields.len(), 1);
        assert_eq!(layout.fields[0].offset, 0);
    }
    let mut invalid = resource(a);
    invalid.class_origin = Some(MirClassResourceOrigin::UniformFields(vec![data]));
    assert!(
        record_param(&context, &invalid).is_err(),
        "tensor uniform remains refused"
    );
    assert!(record_param(&context, &resource(f32_id)).is_err());
}
