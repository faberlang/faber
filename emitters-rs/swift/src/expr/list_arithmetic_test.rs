use super::*;
use crate::SwiftCodegen;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

fn test_codegen(table: &TypeTable) -> SwiftCodegen<'_> {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(Interner::new())),
    )
}

fn typed(v: u64, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn emit(
    types: &TypeTable,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<String, CodegenError> {
    let codegen = test_codegen(types);
    let mut writer = CodeWriter::new();
    super::super::ops::generate_binary_expr(&codegen, lhs, op, lhs, rhs, &mut writer)?;
    Ok(writer.finish())
}

fn issue(err: &CodegenError) -> &str {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("structured issue arg")
}

#[test]
fn unsupported_list_shapes_fail_closed_with_an_issue() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let text = types.primitive(Primitive::String);
    let ints = types.array(number);
    let floats = types.array(float);
    let strings = types.array(text);

    let err = emit(&types, HirBinOp::Mod, &typed(1, ints), &typed(2, ints)).unwrap_err();
    assert_eq!(issue(&err), "swift_lista_operator_unsupported_not_yet");
    let err = emit(
        &types,
        HirBinOp::Add,
        &typed(1, strings),
        &typed(2, strings),
    )
    .unwrap_err();
    assert_eq!(issue(&err), "swift_lista_element_unsupported_not_yet");
    let err = emit(&types, HirBinOp::Add, &typed(1, ints), &typed(2, floats)).unwrap_err();
    assert_eq!(issue(&err), "swift_lista_element_mismatch");
    let err = emit(&types, HirBinOp::Add, &typed(1, ints), &typed(2, float)).unwrap_err();
    assert_eq!(issue(&err), "swift_lista_scalar_unsupported");
}

/// A-20: a decimal element is a scaled-integer carrier, so a bare `$0 * $1` /
/// `$0 / $1` on the carriers skips the rescale (scale 8 × scale 8 is scale
/// 16). The Swift lowering has no decimal rescale for lists and must say so.
#[test]
fn decimal_list_multiply_and_divide_fail_closed() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::D64);
    let list = types.array(d64);
    for op in [HirBinOp::Mul, HirBinOp::Div] {
        let err = emit(&types, op, &typed(1, list), &typed(2, d64)).unwrap_err();
        assert_eq!(issue(&err), "swift_lista_decimal_unsupported_not_yet");
        let err = emit(&types, op, &typed(1, d64), &typed(2, list)).unwrap_err();
        assert_eq!(issue(&err), "swift_lista_decimal_unsupported_not_yet");
        let err = emit(&types, op, &typed(1, list), &typed(2, list)).unwrap_err();
        assert_eq!(issue(&err), "swift_lista_decimal_unsupported_not_yet");
    }
}

/// Add and subtract stay exact on same-scale carriers, so they keep the
/// elementwise lowering.
#[test]
fn decimal_list_add_and_subtract_keep_the_carrier_lowering() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::D64);
    let list = types.array(d64);
    let add = emit(&types, HirBinOp::Add, &typed(1, list), &typed(2, list)).unwrap();
    assert!(add.contains("zip(__left, __right).map { $0 + $1 }"));
    let sub = emit(&types, HirBinOp::Sub, &typed(1, list), &typed(2, d64)).unwrap();
    assert!(sub.contains("return __left.map { $0 - __right }"));
}

#[test]
fn decimal_list_queue_stack_hadamard_fail_closed() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::D64);
    let list = types.array(d64);
    let queue = types.intern(Type::Queue(d64));
    let stack = types.intern(Type::Stack(d64));
    for carrier in [list, queue, stack] {
        for op in [HirBinOp::Hadamard, HirBinOp::HadamardDiv] {
            let err = emit(&types, op, &typed(1, carrier), &typed(2, carrier)).unwrap_err();
            assert_eq!(issue(&err), "swift_lista_decimal_unsupported_not_yet");
        }
    }
}

#[test]
fn integer_list_queue_stack_hadamard_honor_element_landing() {
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let list = types.array(i8_ty);
    let queue = types.intern(Type::Queue(i8_ty));
    let stack = types.intern(Type::Stack(i8_ty));
    let codegen = test_codegen(&types);
    for carrier in [list, queue, stack] {
        let mul = emit(
            &types,
            HirBinOp::Hadamard,
            &typed(1, carrier),
            &typed(2, carrier),
        )
        .unwrap();
        assert!(
            mul.contains("faberXMul(Int128($0), Int128($1))"),
            "got: {mul}"
        );
        assert!(mul.contains("faberXStore("), "got: {mul}");
        assert!(mul.contains("\"collection element\""), "got: {mul}");

        let div = emit(
            &types,
            HirBinOp::HadamardDiv,
            &typed(1, carrier),
            &typed(2, carrier),
        )
        .unwrap();
        assert!(
            div.contains("faberXDiv(Int128($0), Int128($1))"),
            "got: {div}"
        );
        assert!(div.contains("faberXStore("), "got: {div}");

        let expr = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Binary(
                HirBinOp::HadamardDiv,
                Box::new(typed(1, carrier)),
                Box::new(typed(2, carrier)),
            ),
            ty: Some(carrier),
            span: Span::new(0, 0),
        };
        assert!(uses_exact_helper(&codegen, &expr));
    }
}
