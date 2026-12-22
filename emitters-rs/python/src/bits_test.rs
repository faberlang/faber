//! Regression coverage for raw-bit scalar conversions.

use super::bits;
use crate::PythonCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn oversized_bounded_byte_capacity_does_not_wrap_to_scalar_width() {
    let mut interner = Interner::new();
    let little_endian = interner.intern("le");
    let mut types = TypeTable::new();
    let scalar = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    // Multiplying this capacity by eight wraps to eight in release builds.
    let capacity = types.intern_index(IndexExpr::Literal((1_u64 << 61) + 1));
    let target = types.bounded_octeti(capacity);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(scalar),
        span: Span::new(0, 1),
    };
    let conversion = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: vec![little_endian],
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(target),
        span: Span::new(0, 1),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = PythonCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();

    let handled = bits::generate_conversio(&codegen, &conversion, &mut writer)
        .expect("oversized bounded buffer capacity is not a scalar byte width");
    assert!(!handled);
    assert_eq!(writer.finish(), "");
}
