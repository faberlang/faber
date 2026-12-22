//! need 8195a68c: a bounded ascii cell (`ascii<N>`) is the `[UInt8]` byte
//! carrier on the Swift target; the conversion into it checks the length
//! against `N` at the store, and the shapes with no lowering refuse by name.

use crate::SwiftCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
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

fn has_issue(error: &CodegenError, value: &str) -> bool {
    error
        .args
        .iter()
        .any(|arg| arg.name == "issue" && arg.value == value)
}

/// Emit `source ↦ ascii<capacity>` where the source is a literal of the
/// named source type (`ascii`, `text`).
fn emit_resize(
    source_kind: &str,
    capacity: u64,
    with_recovery: bool,
) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let payload = interner.intern("abcdef");
    let source_ty = match source_kind {
        "textus" => types.primitive(Primitive::String),
        "bounded" => {
            let cap = types.intern_index(IndexExpr::Literal(8));
            types.bounded_ascii(cap)
        }
        _ => types.primitive(Primitive::Ascii),
    };
    let cap = types.intern_index(IndexExpr::Literal(capacity));
    let target_ty = types.bounded_ascii(cap);
    let source = expr(
        1,
        HirExpressionKind::Literal(HirLiteral::Ascii(payload)),
        source_ty,
    );
    let recovery = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::Ascii(interner.intern("zz"))),
        target_ty,
    );
    let conversion = expr(
        3,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: with_recovery.then(|| Box::new(recovery)),
            route: None,
            implicit: None,
        },
        target_ty,
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversion, &mut writer)?;
    Ok(writer.finish())
}

#[test]
fn bounded_ascii_conversion_from_textus_is_refused_by_name() {
    let error = emit_resize("textus", 4, false).expect_err("textus source has no lowering");
    assert!(
        has_issue(&error, "swift_bounded_ascii_conversion_unsupported_not_yet"),
        "{error:?}"
    );
}

fn emit_method(method: &str, argc: usize) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let cap = types.intern_index(IndexExpr::Literal(8));
    let cell = types.bounded_ascii(cap);
    let payload = interner.intern("ab");
    let name = interner.intern(method);
    let receiver = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::Ascii(payload)),
        cell,
    );
    let text_argument = matches!(method, "continet" | "finis" | "initium") && argc > 0;
    let arguments = (0..argc)
        .map(|index| {
            let (arg_ty, literal) = if text_argument {
                (text, HirLiteral::String(interner.intern("b")))
            } else {
                (number, HirLiteral::Int(1))
            };
            radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: Span::new(0, 1),
                expr: expr(
                    10 + u32::try_from(index).expect("test argument index fits in u32"),
                    HirExpressionKind::Literal(literal),
                    arg_ty,
                ),
            }
        })
        .collect();
    let method_call = expr(
        1,
        HirExpressionKind::MethodCall(Box::new(receiver), name, Vec::new(), arguments, None),
        number,
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &method_call, &mut writer)?;
    Ok(writer.finish())
}

#[test]
fn bounded_ascii_other_methods_are_refused_by_name() {
    let error = emit_method("appende", 1).expect_err("appende has no lowering");
    assert!(
        has_issue(&error, "swift_bounded_ascii_method_unsupported_not_yet"),
        "{error:?}"
    );
}

#[test]
fn bounded_ascii_lowercase_widens_the_receiver() {
    // need 8195a68c: the whole text surface on a bounded cell reads the cell
    // as a `String`, so the byte carrier widens at the receiver.
    let emitted = emit_method("minuscula", 0).expect("minuscula widens the bounded receiver");
    assert!(emitted.contains("String(decoding: "), "{emitted}");
}

#[test]
fn bounded_ascii_text_method_arguments_widen() {
    // `cell.contains('b')`: the ascii literal argument rides the same `[UInt8]`
    // carrier, and the contains closure takes a `String`, so receiver and
    // argument both widen at the call.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let cap = types.intern_index(IndexExpr::Literal(8));
    let cell = types.bounded_ascii(cap);
    let name = interner.intern("continet");
    let receiver = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::Ascii(interner.intern("ab"))),
        cell,
    );
    let argument = expr(
        3,
        HirExpressionKind::Literal(HirLiteral::Ascii(interner.intern("b"))),
        types.primitive(Primitive::Ascii),
    );
    let call = expr(
        1,
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            name,
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: Span::new(0, 1),
                expr: argument,
            }],
            None,
        ),
        types.primitive(Primitive::Bool),
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &call, &mut writer).expect("continet widens");
    let emitted = writer.finish();
    assert_eq!(emitted.matches("String(decoding: ").count(), 2, "{emitted}");
}

#[test]
fn unbounded_text_text_method_arguments_widen() {
    // The same argument widening on an unbounded `string` receiver: the
    // receiver is already the `String` carrier, only the ascii argument decodes.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let name = interner.intern("continet");
    let receiver = expr(
        2,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("ab"))),
        text,
    );
    let argument = expr(
        3,
        // The checker widens an ascii literal to `string` at the call: the
        // node rides the `string` type while its payload stays ascii.
        HirExpressionKind::Literal(HirLiteral::Ascii(interner.intern("b"))),
        text,
    );
    let call = expr(
        1,
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            name,
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: Span::new(0, 1),
                expr: argument,
            }],
            None,
        ),
        types.primitive(Primitive::Bool),
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &call, &mut writer).expect("continet widens");
    let emitted = writer.finish();
    assert_eq!(emitted.matches("String(decoding: ").count(), 1, "{emitted}");
}

// need 8195a68c: a bounded text cell (`string<N>`) is the `String` carrier;
// the scalar count is checked against `N` at the store.

#[test]
fn symbolic_bounded_list_conversion_refusal_is_english() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let source_ty = types.array(integer);
    let capacity = types.intern_index(IndexExpr::Param(interner.intern("N")));
    let target_ty = types.bounded_array(integer, capacity);
    let source = expr(1, HirExpressionKind::Array(vec![]), source_ty);
    let conversion = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        target_ty,
    );
    let program = empty_program();
    let codegen = SwiftCodegen::new(&program, &types, &interner);
    let mut writer = CodeWriter::new();
    let error = generate_expr(&codegen, &conversion, &mut writer).expect_err("symbolic capacity");
    assert!(has_issue(
        &error,
        "swift_bounded_array_symbolic_capacity_unsupported_not_yet"
    ));
}
