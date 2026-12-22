//! A scalar read on a bounded cell (`textus<N>`, `ascii<N>`) rides the same
//! Swift carrier as the bare type (`String`, `[UInt8]`), so the read must take
//! the scalar helper: the native subscript answers a `Character` (text) or a
//! bare `UInt8` (ascii), never the `Unicode.Scalar` the read is typed as.

use crate::SwiftCodegen;
use crate::expr::{generate_expr, generate_place_expr};
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Emit `<receiver>[1]` where `receiver` is the named carrier and the
/// destination is a `char` (`result` `"char"`) or a bounded string
/// (`result` `"textus<N>"`).
fn emit_index(receiver_kind: &str, result: &str) -> String {
    emit_index_access(receiver_kind, result, false)
}

fn emit_index_access(receiver_kind: &str, result: &str, place: bool) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let one = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.bounded_textus(one);
    let capacity = types.intern_index(IndexExpr::Literal(8));
    let receiver_ty = match receiver_kind {
        "textus<n>" => types.bounded_textus(capacity),
        "ascii<n>" => types.bounded_ascii(capacity),
        "textus" => types.primitive(Primitive::String),
        _ => types.primitive(Primitive::Ascii),
    };
    let result_ty = if result == "char" {
        char_ty
    } else {
        types.bounded_textus(capacity)
    };
    let payload = interner.intern("héll");
    let receiver = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::String(payload)),
        Some(receiver_ty),
    );
    let index = expr(
        3,
        HirExpressionKind::Literal(HirLiteral::Int(1)),
        Some(number),
    );
    let read = expr(
        1,
        HirExpressionKind::Index(Box::new(receiver), Box::new(index)),
        Some(result_ty),
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    if place {
        generate_place_expr(&codegen, &read, &mut writer).expect("index place emits");
    } else {
        generate_expr(&codegen, &read, &mut writer).expect("scalar index emits");
    }
    writer.finish()
}

#[test]
fn bounded_scalar_index_places_do_not_emit_read_closures() {
    for carrier in ["textus<n>", "ascii<n>", "textus", "ascii"] {
        let place = emit_index_access(carrier, "char", true);
        assert!(!place.contains("faberFail("), "{carrier}: {place}");
        assert!(!place.contains("Unicode.Scalar("), "{carrier}: {place}");
        assert!(
            place.contains('[') && place.ends_with(']'),
            "{carrier}: {place}"
        );
    }
}

#[test]
fn bounded_textus_scalar_index_traps_like_bare_textus() {
    let bare = emit_index("textus", "char");
    let bounded = emit_index("textus<n>", "char");
    // The scalar helper, not `String`'s `Character` subscript.
    for code in [&bare, &bounded] {
        assert!(
            code.contains(
                r#"_fabidx < 0 { faberFail("expected non-negative integer index", 70) }"#
            ),
            "{code}"
        );
        assert!(
            code.contains(r#"faberFail("text index out of bounds", 70)"#),
            "{code}"
        );
        assert!(!code.contains("Array("), "{code}");
    }
    assert!(bounded.contains(".unicodeScalars"), "{bounded}");
}

#[test]
fn bounded_ascii_scalar_index_reads_the_byte_as_a_scalar() {
    let bare = emit_index("ascii", "char");
    let bounded = emit_index("ascii<n>", "char");
    assert!(bare.contains("ascii index trap"), "{bare}");
    assert!(bounded.contains("ascii index trap"), "{bounded}");
    // The `[UInt8]` element is wrapped into a `Unicode.Scalar`, never used bare.
    assert!(bounded.contains("Unicode.Scalar("), "{bounded}");
}

#[test]
fn bounded_textus_scalar_index_into_a_bounded_textus_cell_widens() {
    // A `textus<N>` destination takes the one-character `String`, not the
    // scalar, exactly as a bare `textus` destination does.
    let bare = emit_index("textus", "textus<n>");
    let bounded = emit_index("textus<n>", "textus<n>");
    assert!(bare.contains("String("), "{bare}");
    assert!(bounded.contains("String("), "{bounded}");
    assert!(
        bounded.contains(r#"faberFail("text index out of bounds", 70)"#),
        "{bounded}"
    );
}
