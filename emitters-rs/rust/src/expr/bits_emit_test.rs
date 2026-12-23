//! Rust emit pins for the raw-bits `b8 b16 b32 b64` family (need 6a13d711):
//! width-exact `not` and shifts, the negative-count trap, hex display widths,
//! equality and unsigned ordering on the unsigned carrier.

use super::*;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::Interner;
use radix_types::{BitsWidth, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: radix_lexer::Span::new(0, 1),
    }
}

fn lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Int(value)),
        Some(ty),
    )
}

/// A list element type for a list-conversion probe.
#[derive(Clone, Copy)]
enum Elem {
    Bits(BitsWidth),
    Num(radix_types::NumericWidth),
}

/// Rust text (or the refusal) of `[0x01] ↦ list<to> [via hint]` with the
/// source a `list<from>`.
fn list_conversion_between(
    from: Elem,
    to: Elem,
    hint: Option<&str>,
) -> Result<String, CodegenError> {
    let mut types = TypeTable::new();
    let mut intern = |elem: Elem| match elem {
        Elem::Bits(width) => types.bits(width),
        Elem::Num(width) => {
            use radix_types::NumericWidth as W;
            let prim = if matches!(width, W::F16 | W::BF16 | W::F32 | W::F64) {
                Primitive::Float
            } else {
                Primitive::Int
            };
            types.sized_numeric(prim, width)
        }
    };
    let from_elem = intern(from);
    let to_elem = intern(to);
    let source_ty = types.array(from_elem);
    let target_ty = types.array(to_elem);
    let mut interner = Interner::new();
    let params = hint.map(|h| interner.intern(h)).into_iter().collect();
    let source = expr(
        1,
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(lit(2, 1, from_elem))]),
        Some(source_ty),
    );
    let convert = expr(
        3,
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
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &convert, &types, &mut writer, false, false, false)?;
    Ok(writer.finish())
}

#[test]
fn bits_list_half_float_decode_is_refused_by_name() {
    let error = list_conversion_between(
        Elem::Bits(BitsWidth::B8),
        Elem::Num(radix_types::NumericWidth::F16),
        Some("le"),
    )
    .expect_err("a half-float element has no Rust byte layout");
    let args = error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        args[0],
        ("issue", "bits_conversion_unsupported_on_target_not_yet")
    );
    assert_eq!(args[3], ("target", "HirRust"), "{error:?}");
}

/// Rust text (or the refusal) of a conversion between `list<bN>` and text:
/// `encode` is `string ↦ list<bN>`, otherwise `list<bN> ↦ string`.
fn text_conversion(encode: bool, width: BitsWidth) -> Result<String, CodegenError> {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let element = types.bits(width);
    let (source_ty, target_ty) = if encode {
        (text, types.array(element))
    } else {
        (types.array(element), text)
    };
    let interner = Interner::new();
    let source = expr(
        1,
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(lit(2, 1, element))]),
        Some(source_ty),
    );
    let convert = expr(
        3,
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
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &convert, &types, &mut writer, false, false, false)?;
    Ok(writer.finish())
}

#[test]
fn b64_list_text_conversion_is_still_refused_by_name() {
    for encode in [false, true] {
        let error = text_conversion(encode, BitsWidth::B64)
            .expect_err("a 64-bit unit has no text encoding");
        assert!(
            error.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "bits_conversion_unsupported_on_target_not_yet"),
            "{error:?}"
        );
    }
}

/// Rust text (or the refusal) of `source_word ↦ bN` with the source a policy
/// word of `word_width`.
fn word_to_bits(
    word_width: radix_types::NumericWidth,
    pattern: BitsWidth,
) -> Result<String, String> {
    let mut types = TypeTable::new();
    let word = types.intern(radix_types::Type::ModularWord(word_width));
    let bits = types.bits(pattern);
    let interner = Interner::new();
    let source = expr(1, HirExpressionKind::Path(radix_hir::DefId(7)), Some(word));
    let convert = expr(
        3,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: radix_hir::HirConversionTarget::Type(bits),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(bits),
    );
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_is_async: false,
        entry_args_name: None,
    };
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    match crate::expr::generate_expr(&codegen, &convert, &types, &mut writer, false, false, false) {
        Ok(()) => Ok(writer.finish()),
        Err(error) => Err(error
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.clone())
            .unwrap_or_default()),
    }
}

/// A policy word rides its full-width carrier, so the same-width pattern is
/// the exact cast; a narrower pattern keeps the named refusal (the clif
/// planner admits the same pairs).
#[test]
fn same_width_policy_word_to_bits_casts_and_narrower_stays_refused() {
    use radix_types::NumericWidth as W;
    assert_eq!(
        word_to_bits(W::U8, BitsWidth::B8).expect("same-width word converts"),
        "((__faber_unresolved_def) as u8)"
    );
    assert_eq!(
        word_to_bits(W::U64, BitsWidth::B64).expect("full-range word converts"),
        "((__faber_unresolved_def) as u64)"
    );
    assert_eq!(
        word_to_bits(W::UnsignedBits(128), BitsWidth::Width(128)).expect("128-bit word converts"),
        "((__faber_unresolved_def) as u128)"
    );
    assert_eq!(
        word_to_bits(W::U64, BitsWidth::B8),
        Err("bits_conversion_unsupported_on_target_not_yet".to_owned())
    );
}
