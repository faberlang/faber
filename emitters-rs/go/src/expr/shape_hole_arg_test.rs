//! Pins the Go text for a one-hole shape list in `reshape` / `expanded` calls.

use super::*;
use radix_hir::{DefId, HirCallArg, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn shape_arg(id: u32, elements: Vec<HirArrayElement>, ty: TypeId) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Array(elements),
            ty: Some(ty),
            span: span(),
        },
        span: span(),
    }
}

fn tensor_of(types: &mut TypeTable, dims: &[IndexExpr]) -> TypeId {
    let elem = types.primitive(Primitive::Float);
    let dims = dims
        .iter()
        .cloned()
        .map(|dim| types.intern_index(dim))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    types.tensor_with_shape(elem, shape)
}

fn emit(
    types: &TypeTable,
    interner: &Interner,
    receiver: &HirExpression,
    method: &str,
    args: &[HirCallArg],
    result_ty: TypeId,
) -> Result<String, CodegenError> {
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, types, interner);
    let call = MethodCall {
        method: interner.lookup(method).expect("method interned"),
        type_args: &[],
        args,
        result_ty: Some(result_ty),
    };
    let mut writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(&codegen, receiver, &call, &mut writer)?;
    assert!(handled, "one-hole shape call must be handled");
    Ok(writer.finish())
}

#[test]
fn two_holes_stay_fail_closed() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let source = tensor_of(&mut types, &[IndexExpr::Literal(4)]);
    let result = tensor_of(&mut types, &[IndexExpr::Literal(2), IndexExpr::Literal(2)]);
    interner.intern("reshape");
    let receiver = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(source),
        span: span(),
    };
    let args = [shape_arg(
        8,
        vec![
            HirArrayElement::Infer(span()),
            HirArrayElement::Infer(span()),
        ],
        list,
    )];

    let error = emit(&types, &interner, &receiver, "reshape", &args, result)
        .expect_err("two holes must not lower");

    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_shape_inference_hole_unresolved"),
        "expected the unresolved-hole issue, got: {error:?}"
    );
}
