//! Go carrier pins for `list<T, magnitudo N>` (`Type::BoundedArray`): a typed slice
//! whose capacity is enforced at construction and at every catalog `Append`.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirArrayElement, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{BuiltinTensorEdgePolicy, DefId, IndexExpr, Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn int(id: u32, value: u64, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: span(),
    }
}

/// `xs: list<number, magnitudo capacity> ← [1, 2]; xs.appende(3)`
fn emit_push(capacity: IndexExpr) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let cap = types.intern_index(capacity);
    let bounded = types.bounded_array(number, cap);
    let literal = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int(2, 1, number)),
            HirArrayElement::Expr(int(3, 2, number)),
        ]),
        ty: Some(bounded),
        span: span(),
    };
    let local = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: interner.intern("xs"),
            ty: Some(bounded),
            init: Some(literal),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let receiver = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(bounded),
        span: span(),
    };
    let push = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("appende"),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: int(7, 3, number),
                span: span(),
            }],
            None,
        ),
        ty: None,
        span: span(),
    };
    let push_stmt = HirStatement {
        id: HirId(8),
        kind: HirStatementKind::Expr(push),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local, push_stmt], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn bounded_element_zero_unsupported_names_go_target_and_element() {
    let mut types = TypeTable::new();
    let element = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Clamp);
    let capacity = types.intern_index(IndexExpr::Literal(2));
    let bounded = types.bounded_array(element, capacity);
    let interner = Interner::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);

    let error = types::zero_value_to_go(&codegen, bounded)
        .expect_err("bounded edge-policy slots have no Go typed zero");
    let expected_element = format!("{:?}", types.get(element));
    for (name, value) in [
        ("issue", "bounded_element_zero_unsupported_not_yet"),
        ("target", "go"),
        ("element", expected_element.as_str()),
    ] {
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value),
            "expected {name}={value}, got {error:?}"
        );
    }
}

#[test]
fn push_onto_bounded_list_without_literal_capacity_declines() {
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let err = emit_push(IndexExpr::Param(n)).expect_err("a capacity Go cannot see declines");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "go_bounded_list_capacity_unsupported_not_yet"),
        "expected the named capacity issue, got: {err:?}"
    );
}

#[test]
fn bounded_list_literal_reserves_zeroed_capacity_and_reductions_clear_the_tail() {
    for (method, expected) in [
        (
            "detrahe",
            "i0 := len(l_xs)-1; v := l_xs[i0]; l_xs[i0] = 0; l_xs = l_xs[:i0]",
        ),
        (
            "decapita",
            "copy(l_xs, l_xs[1:]); l_xs[len(l_xs)-1] = 0; l_xs = l_xs[:len(l_xs)-1]",
        ),
    ] {
        let code = emit_bounded_remove(method);
        assert!(
            code.contains("make([]int, 4, 4)"),
            "bounded construction must reserve N initialized cells: {code}"
        );
        assert!(
            code.contains("for i := range acc { acc[i] = 0 }"),
            "construction must explicitly fill every carrier cell: {code}"
        );
        assert!(
            code.contains("acc = acc[:3]"),
            "the live slice is the literal's length, not the capacity: {code}"
        );
        assert!(
            !code.contains("acc[:4] { acc[i] = 0 }"),
            "construction must not write past the live slice length: {code}"
        );
        assert!(
            code.contains(expected),
            "{method} must zero the vacated bounded slot before shrinking: {code}"
        );
    }
}

fn emit_bounded_remove(method: &str) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let capacity = types.intern_index(IndexExpr::Literal(4));
    let bounded = types.bounded_array(number, capacity);
    let option = types.option(number);
    let literal = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(int(2, 1, number)),
            HirArrayElement::Expr(int(3, 2, number)),
            HirArrayElement::Expr(int(4, 3, number)),
        ]),
        ty: Some(bounded),
        span: span(),
    };
    let local = HirStatement {
        id: HirId(5),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: interner.intern("xs"),
            ty: Some(bounded),
            init: Some(literal),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let receiver = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(bounded),
        span: span(),
    };
    let remove = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern(method),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(option),
        span: span(),
    };
    let statement = HirStatement {
        id: HirId(8),
        kind: HirStatementKind::Expr(remove),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local, statement], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
        .expect("bounded reduction emits")
}
