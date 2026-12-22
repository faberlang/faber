//! Go decodes bytes/list<b8> into tensors and emits register-to-octeti encodes.

use super::*;
use crate::GoCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirConversionTarget, HirId, HirModule};
use radix_lexer::Interner;
use radix_types::{IndexExpr, NumericWidth, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: radix_lexer::Span::new(0, 1),
    }
}

/// Emit `source ↦ tensor<element, shape>` with an optional endian hint over a
/// literal byte payload, returning the program Go source.
fn emit_bytes_to_tensor(
    source_ty: fn(&mut TypeTable) -> radix_types::TypeId,
    element: fn(&mut TypeTable) -> radix_types::TypeId,
    dims: &[u64],
    hint: Option<&str>,
) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let source_ty = source_ty(&mut types);
    let element_ty = element(&mut types);
    let dims = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    let target_ty = types.tensor_with_shape(element_ty, shape);
    let payload = interner.intern("00 00 80 3f 00 00 00 40");
    let params = hint
        .map(|hint| vec![interner.intern(hint)])
        .unwrap_or_default();
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&program, &types, &interner);
    let conversionn = expr(
        2,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(expr(
                1,
                HirExpressionKind::Literal(HirLiteral::Bytes(payload)),
                Some(source_ty),
            )),
            target: HirConversionTarget::Type(target_ty),
            params,
            recovery: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversionn, &mut writer).expect("bytes to tensor must emit on Go");
    writer.finish()
}

fn bytes_source(types: &mut TypeTable) -> radix_types::TypeId {
    types.primitive(Primitive::Bytes)
}

fn byte_list(types: &mut TypeTable) -> radix_types::TypeId {
    let bits = types.bits(radix_types::BitsWidth::B8);
    types.array(bits)
}

fn f32_element(types: &mut TypeTable) -> radix_types::TypeId {
    types.sized_numeric(Primitive::Float, NumericWidth::F32)
}

fn u8_element(types: &mut TypeTable) -> radix_types::TypeId {
    types.sized_numeric(Primitive::Int, NumericWidth::U8)
}

fn u16_element(types: &mut TypeTable) -> radix_types::TypeId {
    types.sized_numeric(Primitive::Int, NumericWidth::U16)
}

#[test]
fn bytes_to_tensor_decodes_each_element_in_the_hinted_order() {
    let code = emit_bytes_to_tensor(bytes_source, f32_element, &[2], Some("le"));
    assert!(code.contains("binary.LittleEndian.Uint32"), "{code}");
    assert!(code.contains("math.Float32frombits"), "{code}");
    assert!(code.contains("list<b8> tensor length mismatch"), "{code}");
    assert!(code.contains(".Strue(out, shape)"), "{code}");
}

#[test]
fn byte_list_to_tensor_decodes_instead_of_casting_its_elements() {
    let code = emit_bytes_to_tensor(byte_list, u16_element, &[2], Some("be"));
    assert!(code.contains("binary.BigEndian.Uint16"), "{code}");
    assert!(!code.contains("[]uint16{"), "{code}");
}

#[test]
fn an_eight_bit_element_decodes_byte_for_byte_without_a_byte_order() {
    let code = emit_bytes_to_tensor(bytes_source, u8_element, &[8], None);
    assert!(!code.contains("binary."), "{code}");
    assert!(!code.contains("math."), "{code}");
    assert!(code.contains("uint8(src[i])"), "{code}");
    assert!(code.contains("list<b8> tensor length mismatch"), "{code}");
}

#[test]
fn scalar_bytes_conversionn_without_an_endian_hint_declines_by_name() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let capacity = types.intern_index(IndexExpr::Literal(2));
    let target_ty = types.bounded_octeti(capacity);
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&program, &types, &interner);
    let conversionn = expr(
        2,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(expr(
                1,
                HirExpressionKind::Literal(HirLiteral::Int(2)),
                Some(u16_ty),
            )),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        Some(target_ty),
    );
    let mut writer = CodeWriter::new();
    let err = generate_expr(&codegen, &conversionn, &mut writer)
        .expect_err("scalar to bounded octeti must decline on Go");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "go_scalar_octeti_conversio_unsupported_not_yet"),
        "{err:?}"
    );
}
