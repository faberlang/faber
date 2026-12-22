//! Pins the Go spelling of the standard-named tensor lifts and the scalar
//! logistic activation: `tensor.sigmoid`, `tensor.hypot` and `tensor.atan2` keep
//! the runtime carrier and its shape, while scalar `sigmoid` lowers to the
//! saturating tanh composition at the receiver's own float width instead of
//! emitting a method call on a Go float.

use super::call::generate_method_call_expr;
use super::*;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn codegen_with_bindings<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn path_exp(def: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: span(),
    }
}

fn emit_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[HirCallArg],
    result_ty: TypeId,
) -> Result<String, CodegenError> {
    let call = MethodCall {
        method,
        type_args: &[],
        args,
        result_ty: Some(result_ty),
    };
    let mut writer = CodeWriter::new();
    generate_method_call_expr(codegen, receiver, &call, &mut writer)?;
    Ok(writer.finish())
}

fn issue_of(error: &CodegenError) -> &str {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .unwrap_or_default()
}

fn peer_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: span(),
    }
}

fn tensor_ty(types: &mut TypeTable, element: TypeId) -> TypeId {
    let extent = types.intern_index(IndexExpr::Literal(4));
    types.intern(Type::Tensor(element, extent))
}

#[test]
fn tensor_lifts_keep_the_runtime_carrier_spelling() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let tensor = tensor_ty(&mut types, element);
    let sigmoid = interner.intern("sigmoid");
    let hypot = interner.intern("hypot");
    let atan2 = interner.intern("atan2");
    let codegen =
        codegen_with_bindings(&types, &mut interner, &[(1, "a", tensor), (2, "b", tensor)]);
    let receiver = path_exp(1, tensor);
    let peer = peer_arg(path_exp(2, tensor));

    for (method, args, want) in [
        (sigmoid, &[] as &[HirCallArg], "l_a.Sigmoid()"),
        (hypot, std::slice::from_ref(&peer), "l_a.Hypot(l_b)"),
        (atan2, std::slice::from_ref(&peer), "l_a.Atan2(l_b)"),
    ] {
        let code = emit_call(&codegen, &receiver, method, args, tensor).expect("tensor lift emits");
        assert_eq!(code, want);
    }
}

#[test]
fn tensor_float_lift_refuses_a_non_float_element() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let tensor = tensor_ty(&mut types, element);
    let sigmoid = interner.intern("sigmoid");
    let hypot = interner.intern("hypot");
    let codegen =
        codegen_with_bindings(&types, &mut interner, &[(1, "a", tensor), (2, "b", tensor)]);
    let receiver = path_exp(1, tensor);
    let peer = peer_arg(path_exp(2, tensor));

    for (method, args) in [
        (sigmoid, &[] as &[HirCallArg]),
        (hypot, std::slice::from_ref(&peer)),
    ] {
        let error = emit_call(&codegen, &receiver, method, args, tensor)
            .expect_err("an integer element tensor refuses the float lift");
        assert_eq!(
            issue_of(&error),
            "go_tensor_math_element_unsupported_not_yet"
        );
    }
}

#[test]
fn scalar_sigmoid_lowers_to_the_tanh_composition() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let wide = types.primitive(Primitive::Float);
    let narrow = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let sigmoid = interner.intern("sigmoid");
    let codegen = codegen_with_bindings(&types, &mut interner, &[(1, "x", wide), (2, "y", narrow)]);
    let receiver = path_exp(1, wide);

    let code = emit_call(&codegen, &receiver, sigmoid, &[], wide).expect("f64 sigmoid emits");
    assert_eq!(code, "(0.5 * (1 + math.Tanh((l_x) * 0.5)))");
    assert!(!code.contains(".Sigmoid("), "no float method call: {code}");

    let narrow_receiver = path_exp(2, narrow);
    let code =
        emit_call(&codegen, &narrow_receiver, sigmoid, &[], narrow).expect("f32 sigmoid emits");
    assert_eq!(
        code,
        "(0.5 * (1 + float32(math.Tanh(float64((l_y) * 0.5)))))"
    );
}

#[test]
fn scalar_sigmoid_refuses_half_width_cells() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let half = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let sigmoid = interner.intern("sigmoid");
    let codegen = codegen_with_bindings(&types, &mut interner, &[(1, "x", half)]);
    let receiver = path_exp(1, half);

    let error = emit_call(&codegen, &receiver, sigmoid, &[], half)
        .expect_err("a half-width sigmoid has no Go carrier");
    assert_eq!(
        issue_of(&error),
        "go_scalar_sigmoid_width_unsupported_not_yet"
    );
}
