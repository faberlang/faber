use super::*;
use radix_types::{Primitive, TypeTable};

#[test]
fn handler_union_refuses_member_but_accepts_union_payload() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    let union = types.intern(Type::Union(vec![text, number]));
    let alias = types.intern(Type::Alias(radix_hir::DefId(42), union));
    let mut builder = FunctionBuilder::new(&types);
    let span = Span::default();
    let block = builder.fresh_block(span);
    let handler = HandlerContext {
        error_place: MirPlace::temp(builder.push_temp(MirType::semantic(union), span)),
        error_ty: MirType::semantic(union),
        error_block: block,
        resource_locals: Vec::new(),
        resource_temps: Vec::new(),
        depth: 1,
    };
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(union), span));
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(alias), span));
    assert!(!builder.handler_accepts_error(&handler, MirType::semantic(text), span));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_throw_into_a_union_handler_requires_error_payload_injection"
    );
}

#[test]
fn handler_single_type_accepts_its_payload() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let mut builder = FunctionBuilder::new(&types);
    let span = Span::default();
    let block = builder.fresh_block(span);
    let handler = HandlerContext {
        error_place: MirPlace::temp(builder.push_temp(MirType::semantic(text), span)),
        error_ty: MirType::semantic(text),
        error_block: block,
        resource_locals: Vec::new(),
        resource_temps: Vec::new(),
        depth: 1,
    };
    assert!(builder.handler_accepts_error(&handler, MirType::semantic(text), span));
    assert!(builder.errors.is_empty());
}
