use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{BitsWidth, TypeTable};

#[test]
fn typed_handled_width_change_refuses_only_failable_direction() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let b16 = types.bits(BitsWidth::B16);
    let bytes = types.array(b8);
    let words = types.array(b16);
    let typed = types.intern(Type::Error);
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let hint = interner.intern("be");
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(bytes),
        span: Span::new(0, 0),
    };
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = try_generate_bits_list_width_conversion(&mut emitter, &source, words, &[hint], None)
        .unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(
        try_generate_bits_list_width_conversion(
            &mut emitter,
            &source,
            words,
            &[hint],
            Some(&source)
        )
        .unwrap()
    );
    let mut wide = source.clone();
    wide.ty = Some(words);
    assert!(
        try_generate_bits_list_width_conversion(&mut emitter, &wide, bytes, &[hint], None).unwrap()
    );
    let mut writer = CodeWriter::new();
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(text));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    assert!(
        try_generate_bits_list_width_conversion(&mut emitter, &source, words, &[hint], None)
            .unwrap()
    );
}
