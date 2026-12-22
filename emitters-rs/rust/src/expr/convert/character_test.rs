use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

#[test]
fn typed_handled_character_conversion_and_recovery() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let character_ty = Type::BoundedString { capacity: one };
    let character = types.intern(character_ty.clone());
    let typed = types.intern(Type::Error);
    let interner = Interner::new();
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
        ty: Some(integer),
        span: Span::new(0, 0),
    };
    let recovery = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(integer),
        span: Span::new(0, 0),
    };
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = try_emit_character_conversion(
        &mut emitter,
        &source,
        &Type::Primitive(Primitive::Int),
        character,
        &character_ty,
        &[],
        None,
    )
    .unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(
        try_emit_character_conversion(
            &mut emitter,
            &source,
            &Type::Primitive(Primitive::Int),
            character,
            &character_ty,
            &[],
            Some(&recovery)
        )
        .unwrap()
    );
}
