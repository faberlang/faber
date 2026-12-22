//! Go emitter refuses bits-list widths with no Unicode encoding.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirArrayElement, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{BitsWidth, Primitive, Type, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

/// Attempt a `b64` list/text conversion in either direction at the emitter seam.
fn text_conversion(encode: bool) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let b64 = types.intern(Type::Bits(BitsWidth::B64));
    let list = types.array(b64);
    let (source, target_ty) = if encode {
        let word = interner.intern("hello");
        (
            expr(
                1,
                HirExpressionKind::Literal(HirLiteral::String(word)),
                Some(text),
            ),
            list,
        )
    } else {
        let unit = expr(5, HirExpressionKind::Literal(HirLiteral::Int(1)), Some(b64));
        (
            expr(
                1,
                HirExpressionKind::Array(vec![HirArrayElement::Expr(unit)]),
                Some(list),
            ),
            text,
        )
    };
    let span = Span::new(0, 1);
    let convert = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let scribe = expr(
        3,
        HirExpressionKind::FormatCall(interner.intern("§"), vec![convert]),
        None,
    );
    let statement = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(scribe),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn unsupported_b64_text_decode_is_refused_by_name() {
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
            ("from", "list<b64>"),
            ("to", "string"),
            ("target", "go"),
        ],
        "{error:?}"
    );
}

#[test]
fn unsupported_b64_text_encode_is_refused_by_name() {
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
            ("to", "list<b64>"),
            ("target", "go"),
        ],
        "{error:?}"
    );
}
