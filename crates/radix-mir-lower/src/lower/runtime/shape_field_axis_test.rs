use super::*;

const STRUCT: DefId = DefId(301);
const SIZE: Symbol = Symbol(19);
const EXTENT_BINDING: DefId = DefId(302);
const FIELD: Symbol = Symbol(20);

#[test]
fn expression_axis_of_a_generic_record_uses_its_tensor_field_carrier() {
    let mut types = TypeTable::new();
    let fractus = types.primitive(Primitive::Fractus);
    let base = types.intern(Type::Struct(STRUCT));
    let runtime_extent = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(EXTENT_BINDING)));
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(runtime_extent)]));
    let parameter_extent = types.intern_index(IndexExpr::Param(SIZE));
    let field_ty = types.intern(Type::Tensor(fractus, parameter_extent));

    let mut builder = FunctionBuilder::new(&types);
    builder.context.struct_type_params = Arc::new(FxHashMap::from_iter([(STRUCT, vec![SIZE])]));
    builder.context.struct_field_types = Arc::new(FxHashMap::from_iter([(
        STRUCT,
        FxHashMap::from_iter([(FIELD, MirType::semantic(field_ty))]),
    )]));
    builder
        .temps
        .push(MirTemp { id: MirTempId(0), ty: MirType::semantic(applied), span: Span::default() });

    assert_eq!(
        builder.expression_tensor_field_axis(&MirOperand::Temp(MirTempId(0)), 0),
        Some((vec![FIELD], 0))
    );
}
