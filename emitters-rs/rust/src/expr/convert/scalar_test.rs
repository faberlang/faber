use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Type, TypeTable};

#[test]
fn typed_handled_regex_refuses_but_recovery_and_text_channel_work() {
    let mut types = TypeTable::new();
    let typed = types.intern(Type::Error);
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let pattern = interner.intern("abc");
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
        kind: HirExpressionKind::Literal(HirLiteral::String(pattern)),
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = generate_regex_conversion_expr(&mut emitter, &source, None).unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(generate_regex_conversion_expr(&mut emitter, &source, Some(&source)).is_ok());
    let mut writer = CodeWriter::new();
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(text));
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    assert!(generate_regex_conversion_expr(&mut emitter, &source, None).is_ok());
}
