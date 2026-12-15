use super::*;
use radix_hir::{
    DefId, HirBreakableKind, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLocal, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};

fn expression(kind: HirExpressionKind) -> HirExpression {
    HirExpression { id: HirId(0), kind, ty: None, span: Span::default() }
}

fn path(id: DefId) -> HirExpression {
    expression(HirExpressionKind::Path(id))
}

fn arguments(expressions: Vec<HirExpression>) -> Vec<HirCallArg> {
    expressions
        .into_iter()
        .map(|expr| HirCallArg { name: None, spread: false, marker: None, expr, span: Span::default() })
        .collect()
}

fn call(callee: HirExpression, args: Vec<HirExpression>) -> HirExpression {
    expression(HirExpressionKind::Call(Box::new(callee), Vec::new(), arguments(args), None))
}

fn helper_call(helper: DefId) -> HirExpression {
    call(path(helper), Vec::new())
}

fn closure(body: HirExpression) -> HirExpression {
    expression(HirExpressionKind::Closure(Vec::new(), None, None, Box::new(body)))
}

fn method(receiver: HirExpression, args: Vec<HirExpression>) -> HirExpression {
    expression(HirExpressionKind::MethodCall(
        Box::new(receiver),
        Interner::new().intern("invoke"),
        Vec::new(),
        arguments(args),
        None,
    ))
}

fn local(id: DefId, init: HirExpression) -> HirLocal {
    HirLocal {
        def_id: id,
        name: Interner::new().intern("callback"),
        ty: None,
        init: Some(init),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    }
}

fn block(expressions: Vec<HirExpression>, eligible: bool) -> HirExpression {
    expression(HirExpressionKind::Block(HirBlock {
        statements: expressions
            .into_iter()
            .map(|expr| HirStatement { id: HirId(0), kind: HirStatementKind::Expr(expr), span: Span::default() })
            .collect(),
        breakable: eligible.then_some(HirBreakableKind::DoEligible),
        ..Default::default()
    }))
}

#[test]
fn host_roots_argument_closure_requests_helper_but_creation_stays_inert() {
    let helper = DefId(41);
    let callback = closure(helper_call(helper));
    let mut calls = Calls::new(true);
    calls.visit_expr(&callback);
    calls.visit_local(&local(DefId(42), callback.clone()));
    assert!(calls.calls.is_empty(), "creating a closure does not execute its body");

    calls.visit_expr(&call(path(DefId(50)), vec![callback]));
    assert!(calls.calls.contains(&(helper, true)));
}

#[test]
fn host_roots_method_receiver_expands_local_closure_alias() {
    let helper = DefId(41);
    let original = DefId(42);
    let alias = DefId(43);
    let mut calls = Calls::new(false);
    calls.visit_local(&local(original, closure(helper_call(helper))));
    calls.visit_local(&local(alias, path(original)));
    assert!(calls.calls.is_empty(), "closure bindings and aliases stay inert");

    calls.visit_expr(&block(vec![method(path(alias), Vec::new())], true));
    assert!(calls.calls.contains(&(helper, true)));
    assert!(!calls.active, "a callback does not retain the invocation scope's permission");
}

#[test]
fn host_roots_call_and_method_arguments_expand_aliases_in_each_active_state() {
    let helper = DefId(41);
    let original = DefId(42);
    let alias = DefId(43);
    for invocation in [
        call(path(DefId(50)), vec![path(alias)]),
        method(path(DefId(50)), vec![path(alias)]),
    ] {
        let mut calls = Calls::new(false);
        calls.visit_local(&local(original, closure(helper_call(helper))));
        calls.visit_local(&local(alias, path(original)));
        calls.visit_expr(&invocation);
        calls.visit_expr(&block(vec![invocation.clone()], true));
        assert_eq!(
            calls
                .calls
                .iter()
                .filter(|(id, _)| *id == helper)
                .copied()
                .collect::<Vec<_>>(),
            [(helper, false), (helper, true)],
            "an inactive visit must not suppress a later eligible callback"
        );
        assert!(!calls.active);
    }
}

#[test]
fn host_roots_method_literal_receiver_and_argument_request_helpers() {
    let receiver_helper = DefId(41);
    let argument_helper = DefId(42);
    let mut calls = Calls::new(true);
    calls.visit_expr(&method(
        closure(helper_call(receiver_helper)),
        vec![closure(helper_call(argument_helper))],
    ));
    assert_eq!(calls.calls, [(receiver_helper, true), (argument_helper, true)]);
}

#[test]
fn host_roots_callback_positions_keep_ordinary_expression_traversal() {
    let receiver_helper = DefId(41);
    let argument_helper = DefId(42);
    for invocation in [
        call(helper_call(receiver_helper), vec![helper_call(argument_helper)]),
        method(helper_call(receiver_helper), vec![helper_call(argument_helper)]),
    ] {
        let mut calls = Calls::new(true);
        calls.visit_expr(&invocation);
        assert_eq!(calls.calls, [(receiver_helper, true), (argument_helper, true)]);
    }
}

#[test]
fn host_roots_direct_literal_and_local_closure_invocation_still_work() {
    let helper = DefId(41);
    let callback = DefId(42);
    for callee in [closure(helper_call(helper)), path(callback)] {
        let mut calls = Calls::new(true);
        calls.visit_local(&local(callback, closure(helper_call(helper))));
        calls.visit_expr(&call(callee, Vec::new()));
        assert!(calls.calls.contains(&(helper, true)));
    }
}

#[test]
fn host_roots_callback_permission_follows_invocation_not_creation() {
    let helper = DefId(41);
    let callback = DefId(42);
    let mut calls = Calls::new(true);
    calls.visit_local(&local(callback, closure(helper_call(helper))));
    calls.active = false;
    calls.visit_expr(&call(path(DefId(50)), vec![path(callback)]));
    assert!(calls.calls.contains(&(helper, false)));
    assert!(
        !calls.calls.contains(&(helper, true)),
        "creation must not capture eligibility permission"
    );
}

#[test]
fn host_roots_callback_inner_eligible_region_restores_surrounding_state() {
    let inner_helper = DefId(41);
    let outer_helper = DefId(42);
    let body = block(
        vec![block(vec![helper_call(inner_helper)], true), helper_call(outer_helper)],
        false,
    );
    let mut calls = Calls::new(false);
    // Even an eligible region inside an unused initializer must stay inert.
    calls.visit_local(&local(DefId(43), closure(body.clone())));
    assert_eq!(calls.calls, Vec::<(DefId, bool)>::new());
    calls.visit_expr(&call(path(DefId(50)), vec![closure(body)]));
    calls.visit_expr(&helper_call(DefId(44)));
    assert!(calls.calls.contains(&(inner_helper, true)));
    assert!(calls.calls.contains(&(outer_helper, false)));
    assert!(calls.calls.contains(&(DefId(44), false)));
    assert!(!calls.active);
}

#[test]
fn host_roots_recursive_callback_terminates_in_each_active_state() {
    let helper = DefId(41);
    let callback = DefId(42);
    let recursive_call = call(path(DefId(50)), vec![path(callback)]);
    let body = block(vec![helper_call(helper), recursive_call.clone()], false);
    let mut calls = Calls::new(false);
    calls.visit_local(&local(callback, closure(body)));
    calls.visit_expr(&recursive_call);
    calls.visit_expr(&block(vec![recursive_call.clone()], true));
    calls.visit_expr(&recursive_call);
    assert_eq!(
        calls
            .calls
            .iter()
            .filter(|(id, _)| *id == helper)
            .copied()
            .collect::<Vec<_>>(),
        [(helper, false), (helper, true)],
        "recursive callback expansion is bounded separately for each permission state"
    );
    assert!(calls.visited_closures.contains(&(callback, false)));
    assert!(calls.visited_closures.contains(&(callback, true)));
    assert!(!calls.active);
}
