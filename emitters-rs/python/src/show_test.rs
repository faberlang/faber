use super::*;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

/// Ruling 2026-10-13: one value serves every hole that names an argument. A
/// repeated hole whose argument is not a literal or a bare path must not
/// re-emit the argument expression: `"§0, §0"(7351 + 2)` evaluates the sum
/// once and reads the binding for the second hole.
#[test]
fn latin_format_repeated_hole_evaluates_once() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let template = interner.intern("§0, §0");
    let int_arg = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(numerus),
        span: Span::new(0, 1),
    };
    let lhs = int_arg(1, 7351);
    let rhs = int_arg(2, 2);
    let sum = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(lhs), Box::new(rhs)),
        ty: Some(numerus),
        span: Span::new(0, 1),
    };
    let args = vec![sum];
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = PythonCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    write_scriptum(
        &codegen,
        codegen.resolve_symbol(template),
        &args,
        &mut writer,
    )
    .expect("emits a repeated effectful hole once");
    let text = writer.finish();
    assert_eq!(text.matches(":=").count(), 1, "{text}");
    assert_eq!(text.matches("7351").count(), 1, "{text}");
    assert!(text.matches("_faber_s").count() >= 2, "{text}");
}
