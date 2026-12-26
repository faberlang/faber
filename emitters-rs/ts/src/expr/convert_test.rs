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

#[test]
fn value_to_signed_and_unsigned_use_checked_value_number() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let value_ty = types.primitive(Primitive::Value);
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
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
        kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
        ty: Some(value_ty),
        span: Span::new(0, 1),
    };

    let mut signed_writer = CodeWriter::new();
    write_conversion_expr(
        &codegen,
        &source,
        &HirConversionTarget::Type(signed_ty),
        &[],
        None,
        &mut signed_writer,
    )
    .unwrap();
    let signed_ts = signed_writer.finish();
    assert!(signed_ts.contains("number | bigint"), "{signed_ts}");
    assert!(
        signed_ts.contains("-9223372036854775808n") && signed_ts.contains("9223372036854775807n"),
        "{signed_ts}"
    );

    let mut unsigned_writer = CodeWriter::new();
    write_conversion_expr(
        &codegen,
        &source,
        &HirConversionTarget::Type(unsigned_ty),
        &[],
        None,
        &mut unsigned_writer,
    )
    .unwrap();
    let unsigned_ts = unsigned_writer.finish();
    assert!(unsigned_ts.contains("number | bigint"), "{unsigned_ts}");
    assert!(
        unsigned_ts.contains("0n") && unsigned_ts.contains("18446744073709551615n"),
        "{unsigned_ts}"
    );
}
