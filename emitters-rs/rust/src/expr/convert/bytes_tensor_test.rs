use super::*;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

/// Emit `target ↤ 0x01020304 via <hint>` where `target : list<b8, [4]>` and the
/// source is a `u32`, returning the emitted Rust text or the refusal.
fn scalar_to_bounded_bytes_via(hint: Option<&str>) -> Result<String, CodegenError> {
    let mut types = TypeTable::new();
    let source_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let capacity = types.intern_index(IndexExpr::Literal(4));
    let target_ty = types.bounded_octeti(capacity);
    let mut interner = Interner::new();
    let params = hint.map(|h| interner.intern(h)).into_iter().collect();
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let target = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(radix_hir::DefId(9001)),
        ty: Some(target_ty),
        span: Span::new(0, 0),
    };
    let source = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0x0102_0304)),
        ty: Some(source_ty),
        span: Span::new(0, 0),
    };
    let assign = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::ConversionAssign {
            target: Box::new(target),
            source: Box::new(source),
            recovery: None,
            params,
        },
        ty: Some(target_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &assign, &types, &mut writer, false, false, false)?;
    Ok(writer.finish())
}

#[test]
fn conversion_assign_forwards_endian_hint_to_scalar_bytes_encode() {
    let little = scalar_to_bounded_bytes_via(Some("le")).expect("via le must emit");
    assert!(little.contains("to_le_bytes()"), "{little}");
    assert!(
        !little.contains("rust_scalar_octeti_endian_hint_missing"),
        "{little}"
    );
    let big = scalar_to_bounded_bytes_via(Some("be")).expect("via be must emit");
    assert!(big.contains("to_be_bytes()"), "{big}");
    assert!(
        !big.contains("rust_scalar_octeti_endian_hint_missing"),
        "{big}"
    );
    let missing = scalar_to_bounded_bytes_via(None).expect_err("missing hint must refuse");
    assert!(
        missing.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_scalar_octeti_endian_hint_missing"),
        "{missing:?}"
    );
}
