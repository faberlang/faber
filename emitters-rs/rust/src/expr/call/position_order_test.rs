use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};

#[test]
fn position_emits_receiver_before_callback_once() {
    let interner = Interner::new();
    let mut types = radix_types::TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let list = types.array(int);
    let result = types.option(int);
    let span = Span::new(0, 1);
    let expression = |id, value, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span,
    };
    let receiver = expression(1, 123, list);
    let args = [HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: expression(2, 456, int),
        span,
    }];
    let entry = intrinsics::lookup_method(intrinsics::IntrinsicReceiver::List, "positio", 1)
        .expect("position catalog row");
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    assert!(
        generate_list_method(
            &mut emitter,
            &receiver,
            entry,
            int,
            &args,
            Some(result),
            false,
            false
        )
        .unwrap()
    );
    let out = writer.finish();
    assert_eq!(out.matches("123").count(), 1, "{out}");
    assert_eq!(out.matches("456").count(), 1, "{out}");
    assert!(out.find("123") < out.find("456"), "{out}");
    assert!(out.contains(".position("), "{out}");
}
