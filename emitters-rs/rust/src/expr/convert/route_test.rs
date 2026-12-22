use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn typed_handled_ordo_only_refuses_failable_row() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let typed = types.intern(Type::Error);
    let interner = Interner::new();
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let source = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(integer),
        span: Span::new(0, 0),
    };
    let policy =
        ExprEmitPolicy::new(false, false, false).with_handled_result_label("handler", Some(typed));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
    let err = generate_order_conversion(
        &mut emitter,
        &source,
        HirEnumConversionRow::FromInt,
        &[],
        None,
    )
    .unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rust_typed_handled_conversion_not_yet")
    );
    assert!(
        generate_order_conversion(
            &mut emitter,
            &source,
            HirEnumConversionRow::ToInt,
            &[],
            None
        )
        .is_ok()
    );
    assert!(
        generate_order_conversion(
            &mut emitter,
            &source,
            HirEnumConversionRow::FromInt,
            &[],
            Some(&source)
        )
        .is_ok()
    );
}

#[test]
fn typed_handled_container_and_json_routes() {
    use radix_hir::HirConversionTarget;
    use radix_types::{BitsWidth, IndexExpr, NumericWidth};

    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bytes = types.primitive(Primitive::Bytes);
    let text = types.primitive(Primitive::String);
    let json = types.primitive(Primitive::Json);
    let value = types.primitive(Primitive::Value);
    let ascii_unbounded = types.primitive(Primitive::Ascii);
    let typed = types.intern(Type::Error);
    let record_def = radix_hir::DefId(100);
    let record = types.intern(Type::Struct(record_def));
    let two = types.intern_index(IndexExpr::Literal(2));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let tensor = types.tensor_with_shape(elem, shape);
    let sparse = types.sparsa_with_shape(elem, shape);
    let matrix = types.matrix_with_shape(elem, shape);
    let array = types.array(elem);
    let vector = types.vector_with_width(elem, two);
    let packed_elem = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let packed = types.tensor_with_shape(packed_elem, shape);
    let b32 = types.bits(BitsWidth::B32);
    let words = types.array(b32);
    let bounded = types.bounded_array(elem, two);
    let bounded_wide = types.bounded_array(elem, four);
    let ascii = types.bounded_ascii(two);
    let ascii_wide = types.bounded_ascii(four);
    let bounded_bytes = types.bounded_octeti(two);
    let bounded_bytes_wide = types.bounded_octeti(four);
    let b8 = types.bits(BitsWidth::B8);
    // Construct the noncanonical bounded-list carrier to exercise this bridge;
    // bounded_array(b8, ...) normally canonicalizes to bounded bytes.
    let bounded_bits = types.intern(Type::BoundedArray {
        element: b8,
        capacity: two,
    });
    let bounded_bits_wide = types.intern(Type::BoundedArray {
        element: b8,
        capacity: four,
    });
    let bounded_text = types.bounded_textus(two);
    let narrow_byte = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let b16 = types.bits(BitsWidth::B16);
    let bits16 = types.array(b16);
    let i16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let ints16 = types.array(i16);
    let bounded_bits16 = types.bounded_array(b16, two);
    let bounded_bits16_wide = types.bounded_array(b16, four);
    let bounded_ints16 = types.bounded_array(i16, two);
    let bounded_ints16_wide = types.bounded_array(i16, four);
    let rank_one_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let rank_one = types.tensor_with_shape(elem, rank_one_shape);
    let mut interner = Interner::new();
    let hint = interner.intern("le");
    let record_name = interner.intern("Record");
    let field_name = interner.intern("number");
    let module = HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(100),
            def_id: record_def,
            annotations: vec![],
            kind: radix_hir::HirItemKind::Struct(radix_hir::HirStruct {
                name: record_name,
                type_params: vec![],
                fields: vec![radix_hir::HirField {
                    def_id: radix_hir::DefId(101),
                    name: field_name,
                    ty: elem,
                    modifier: None,
                    sponte: false,
                    annotations: vec![],
                    init: None,
                    span: Span::new(0, 0),
                }],
                methods: vec![],
                implements: vec![],
            }),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);
    let render = |from, to, channel, recovery: bool, params: &[_]| {
        let source = HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
            ty: Some(from),
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        let policy = ExprEmitPolicy::new(false, false, false)
            .with_handled_result_label("handler", Some(channel));
        let mut emitter = ExprEmitter::new(&codegen, &types, &mut writer, policy);
        super::super::generate_conversion_expr_with_emitter(
            &mut emitter,
            &source,
            &HirConversionTarget::Type(to),
            params,
            recovery.then_some(&source),
            Some(to),
        )
    };
    for (from, to, params) in [
        (bytes, tensor, &[hint][..]),
        (bytes, packed, &[hint][..]),
        (packed, bytes, &[hint][..]),
        (packed, words, &[][..]),
        (bytes, vector, &[hint][..]),
        (tensor, bytes, &[hint][..]),
        (tensor, matrix, &[][..]),
        (tensor, sparse, &[][..]),
        (sparse, tensor, &[][..]),
        (tensor, array, &[][..]),
        (array, tensor, &[][..]),
        (array, bounded, &[][..]),
        (bounded_wide, bounded, &[][..]),
        (ascii_wide, ascii, &[][..]),
        (bytes, bounded_bytes, &[][..]),
        (bounded_bits_wide, bounded_bytes, &[][..]),
        (bounded_bits16_wide, bounded_ints16, &[][..]),
        (bounded_ints16_wide, bounded_bits16, &[][..]),
        (ascii_unbounded, ascii, &[][..]),
        (text, bounded_text, &[][..]),
        (value, json, &[][..]),
        (text, json, &[][..]),
        (record, json, &[][..]),
        (json, record, &[][..]),
    ] {
        let err = render(from, to, typed, false, params).expect_err(&format!("{from:?} -> {to:?}"));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "rust_typed_handled_conversion_not_yet"),
            "{from:?} -> {to:?}: {err:?}"
        );
    }
    for (from, to, params) in [
        (bytes, tensor, &[hint][..]),
        (bytes, packed, &[hint][..]),
        (bytes, vector, &[hint][..]),
        (array, tensor, &[][..]),
        (array, bounded, &[][..]),
        (bounded_bits_wide, bounded_bytes, &[][..]),
        (bounded_bits16_wide, bounded_ints16, &[][..]),
        (bounded_ints16_wide, bounded_bits16, &[][..]),
        (value, json, &[][..]),
        (text, json, &[][..]),
        (record, json, &[][..]),
        (json, record, &[][..]),
    ] {
        assert!(
            render(from, to, typed, true, params).is_ok(),
            "recovery {from:?} -> {to:?}"
        );
        assert!(
            render(from, to, text, false, params).is_ok(),
            "text {from:?} -> {to:?}"
        );
    }
    // These routes have no inline recovery ladder, but a text handler can
    // carry their errors instead of triggering the typed-channel refusal.
    for (from, to, params) in [
        (packed, bytes, &[hint][..]),
        (tensor, bytes, &[hint][..]),
        (packed, words, &[][..]),
        (tensor, matrix, &[][..]),
        (tensor, sparse, &[][..]),
        (sparse, tensor, &[][..]),
        (tensor, array, &[][..]),
    ] {
        assert!(
            render(from, to, text, false, params).is_ok(),
            "text {from:?} -> {to:?}"
        );
    }
    assert!(render(bounded, rank_one, typed, true, &[]).is_ok());
    assert!(render(bounded, bounded_wide, typed, false, &[]).is_ok());
    assert!(render(bounded_bits, bounded_bytes_wide, typed, false, &[]).is_ok());
    assert!(render(bounded_bits, bounded_bytes, typed, false, &[]).is_ok());
    assert!(render(ascii, ascii_wide, typed, false, &[]).is_ok());
    assert!(render(narrow_byte, bytes, typed, false, &[hint]).is_ok());
    assert!(render(bits16, ints16, typed, false, &[hint]).is_ok());
    assert!(render(bounded_bits16, bounded_ints16, typed, false, &[]).is_ok());
    assert!(render(bounded_bits16, bounded_ints16_wide, typed, false, &[]).is_ok());
    assert!(render(bounded_ints16, bounded_bits16, typed, false, &[]).is_ok());
    assert!(render(matrix, tensor, typed, false, &[]).is_ok());
    assert!(render(vector, tensor, typed, false, &[]).is_ok());
}
