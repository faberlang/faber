use super::*;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};

#[test]
fn null_call_default_lifts_the_success_to_an_option() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let boolean = types.primitive(Primitive::Bool);
    let optional = types.option(boolean);
    let null = types.primitive(Primitive::None);
    let error = types.primitive(Primitive::String);
    let module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let default = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: Some(null),
        span: Span::default(),
    };
    for success_ty in [boolean, optional] {
        let value = HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
            ty: Some(success_ty),
            span: Span::default(),
        };
        let body = HirBlock::simple(Vec::new(), Some(Box::new(value)), Span::default());
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        generate_call_default_expr_with_emitter(
            &mut emitter,
            &body,
            &default,
            Some(error),
            Some(optional),
        )
        .expect("call default should emit");
        let emitted = writer.finish();
        assert!(emitted.contains("Err(_) => None"), "{emitted}");
        if success_ty == optional {
            assert!(emitted.contains("<Option<bool>>::from("), "{emitted}");
        } else {
            assert!(emitted.contains("=> Some("), "{emitted}");
        }
    }
}
