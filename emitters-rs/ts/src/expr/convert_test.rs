//! Conversion routing keeps character rows and the fallback distinct.

use super::*;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};

#[test]
fn character_conversion_and_non_character_fallback() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let character = types.bounded_textus(one);
    let source_text = interner.intern("x");
    let module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&module, &types, &interner);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(source_text)),
        ty: Some(text),
        span: Span::new(0, 1),
    };
    let mut writer = CodeWriter::new();
    write_conversion_expr(
        &codegen,
        &source,
        &HirConversionTarget::Type(character),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let result = writer.finish();
    assert!(result.contains("scalars.length !== 1"), "{result}");
    assert!(
        result.contains("text to character conversion failed"),
        "{result}"
    );
    let mut writer = CodeWriter::new();
    write_conversion_expr(
        &codegen,
        &source,
        &HirConversionTarget::Type(text),
        &[],
        None,
        &mut writer,
    )
    .unwrap();
    let result = writer.finish();
    assert!(!result.contains("scalars.length"), "{result}");
    assert!(result.contains('x'), "{result}");
}
