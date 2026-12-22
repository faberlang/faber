//! Raw-bits (`b8 b16 b32 b64`) emission on the Swift target: the carrier is
//! the same-width unsigned integer; shifts and display go through the
//! `faberBits*` helpers (need 6a13d711).

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn lit(id: u32, value: u64, ty: radix_types::TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Int(value)),
        Some(ty),
    )
}

fn conversion(
    source_ty: Type,
    target_ty: Type,
    value: u64,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let source = types.intern(source_ty);
    let target = types.intern(target_ty);
    let span = Span::new(0, 1);
    let convert = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(lit(1, value, source)),
            target: radix_hir::HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    let statement = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(convert),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn bits_width_change_declines_by_name() {
    use radix_types::NumericWidth;
    let error = conversion(
        Type::Bits(BitsWidth::B8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16),
        1,
    )
    .expect_err("a width-changing bits conversion is refused");
    assert!(
        error
            .args
            .iter()
            .any(|arg| format!("{arg:?}").contains("bits_conversion_unsupported_on_target_not_yet")),
        "{error:?}"
    );
}

/// Swift text (or the refusal) of `nota [0x01] ↦ list<target>`, the source a
/// `list<b8>` and an optional `via le` clause.
fn list_conversion(
    target_width: radix_types::NumericWidth,
    via_le: bool,
) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let source_ty = types.array(b8);
    let element = types.sized_numeric(Primitive::Int, target_width);
    let target_ty = types.array(element);
    let params = if via_le {
        vec![interner.intern("le")]
    } else {
        Vec::new()
    };
    let span = Span::new(0, 1);
    let source = expr(
        1,
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(lit(5, 1, b8))]),
        Some(source_ty),
    );
    let convert = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(target_ty),
            params,
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let statement = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(convert),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn list_width_decode_is_refused_by_name() {
    let error = list_conversion(radix_types::NumericWidth::U16, true)
        .expect_err("a width-changing list decode is refused");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            ("issue", "bits_conversion_unsupported_on_target_not_yet"),
            ("from", "list<b8>"),
            ("to", "list<u16>"),
            ("target", "swift"),
        ],
        "{error:?}"
    );
}

/// Swift text (or the refusal) of a conversion between `list<b8|b16>` and
/// text: `encode` is `string ↦ list<b16>`, otherwise `list<b8> ↦ string`.
fn text_conversion(encode: bool) -> Result<String, radix_codegen_shared::CodegenError> {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let (source_ty, target_ty, element) = if encode {
        let b16 = types.intern(Type::Bits(BitsWidth::B16));
        (text, types.array(b16), b16)
    } else {
        // `list<b8> ↦ string` is the UTF-8 decode the retired `bytes` word
        // had and emits (need 6a13d711); the wider widths stay refused.
        let b16 = types.intern(Type::Bits(BitsWidth::B16));
        (types.array(b16), text, b16)
    };
    let span = Span::new(0, 1);
    let source = expr(
        1,
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(lit(5, 1, element))]),
        Some(source_ty),
    );
    let convert = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let statement = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(convert),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn list_text_decode_is_refused_by_name() {
    let error = text_conversion(false).expect_err("a list-of-bits text decode is refused");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            ("issue", "bits_conversion_unsupported_on_target_not_yet"),
            ("from", "list<b16>"),
            ("to", "string"),
            ("target", "swift"),
        ],
        "{error:?}"
    );
}

#[test]
fn list_text_encode_is_refused_by_name() {
    let error = text_conversion(true).expect_err("a list-of-bits text encode is refused");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args,
        [
            ("issue", "bits_conversion_unsupported_on_target_not_yet"),
            ("from", "string"),
            ("to", "list<b16>"),
            ("target", "swift"),
        ],
        "{error:?}"
    );
}
