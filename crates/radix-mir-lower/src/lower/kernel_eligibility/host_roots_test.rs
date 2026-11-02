use super::*;
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLocal};
use radix_lexer::{Interner, Span};

fn path(id: DefId) -> HirExpression {
    HirExpression { id: HirId(0), kind: HirExpressionKind::Path(id), ty: None, span: Span::default() }
}

fn helper_call(helper: DefId) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Call(Box::new(path(helper)), Vec::new(), Vec::new(), None),
        ty: None,
        span: Span::default(),
    }
}

#[test]
fn host_roots_argument_closure_requests_helper_but_creation_stays_inert() {
    let helper = DefId(41);
    let closure = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Clausura(Vec::new(), None, None, Box::new(helper_call(helper))),
        ty: None,
        span: Span::default(),
    };
    let mut calls = Calls::new(true);
    calls.visit_expr(&closure);
    assert!(calls.calls.is_empty(), "creating a closure does not execute its body");

    let argument = HirCallArg { name: None, spread: false, marker: None, expr: closure, span: Span::default() };
    let call = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Call(Box::new(path(DefId(50))), Vec::new(), vec![argument], None),
        ty: None,
        span: Span::default(),
    };
    calls.visit_expr(&call);
    assert!(calls.calls.contains(&(helper, true)));
}

#[test]
fn host_roots_method_receiver_expands_local_closure_alias() {
    let helper = DefId(41);
    let alias = DefId(42);
    let mut calls = Calls::new(true);
    calls.visit_local(&HirLocal {
        def_id: alias,
        name: Interner::new().intern("callback"),
        ty: None,
        init: Some(HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::Clausura(Vec::new(), None, None, Box::new(helper_call(helper))),
            ty: None,
            span: Span::default(),
        }),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size_decl: false,
        size_static: false,
    });
    let method = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(path(alias)),
            Interner::new().intern("invoke"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: None,
        span: Span::default(),
    };
    calls.visit_expr(&method);
    assert!(calls.calls.contains(&(helper, true)));
}
