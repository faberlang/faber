//! Swift declines `bytes ↦ tensor<E, [shape]> via le|be` by name.

use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn expr(kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty,
        span: Span::new(0, 0),
    }
}

#[test]
fn octeti_to_tensor_is_declined_by_name() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let target_ty = types.tensor_with_shape(f32_ty, shape);
    let payload = interner.intern("00 00 80 3f 00 00 00 40");
    let hint = interner.intern("le");
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    let source = expr(
        HirExpressionKind::Literal(HirLiteral::Bytes(payload)),
        Some(bytes),
    );
    let mut writer = CodeWriter::new();
    let err = generate_conversio_expr(
        &codegen,
        &source,
        &HirConversionTarget::Type(target_ty),
        &[hint],
        None,
        &mut writer,
    )
    .expect_err("octeti to tensor must decline on Swift");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "swift_list_b8_to_tensor_unsupported_not_yet"),
        "{err:?}"
    );
}
