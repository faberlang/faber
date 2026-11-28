use super::*;

fn lower_with_handler(types: &TypeTable, error_ty: TypeId) -> (FunctionBuilder<'_>, Option<MirOperand>) {
    let mut builder = FunctionBuilder::new(types);
    let span = Span::default();
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let error_block = builder.fresh_block(span);
    let error_ty = MirType::semantic(error_ty);
    let error_place = MirPlace::temp(builder.push_temp(error_ty, span));
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    let source = MirOperand::Temp(builder.push_temp(MirType::semantic(text), span));
    let result = builder.lower_handled_conversio(HandledConversio {
        source,
        shape: None,
        source_ty: MirType::semantic(text),
        target: number,
        params: &[],
        return_ty: MirType::semantic(number),
        struct_defaults: Vec::new(),
        handler: HandlerContext {
            error_place,
            error_ty,
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: 1,
        },
        span,
    });
    (builder, result)
}

#[test]
fn handled_conversion_refuses_union_helper_channel() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    let union = types.intern(Type::Union(vec![text, number]));
    let (builder, result) = lower_with_handler(&types, union);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_conversion_into_a_union_handler_requires_error_payload_injection"
    );
    assert!(builder.synthetic_functions.is_empty());
}

#[test]
fn handled_conversion_refuses_aliased_union_helper_channel() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    let union = types.intern(Type::Union(vec![text, number]));
    let alias = types.intern(Type::Alias(DefId(42), union));
    let (builder, result) = lower_with_handler(&types, alias);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert!(builder.synthetic_functions.is_empty());
}

#[test]
fn handled_conversion_keeps_text_helper_channel() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let (builder, result) = lower_with_handler(&types, text);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetic_functions.len(), 1);
}
