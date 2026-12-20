use super::derive_failable_defs;
use crate::{
    DefId, HirBlock, HirCatch, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirMethod, HirModule, HirReceiver, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type, TypeTable};

fn throw_expr(
    id: u32,
    text: &str,
    interner: &mut Interner,
    span: radix_lexer::Span,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(id + 1),
            kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern(text))),
            ty: None,
            span,
        })),
        ty: None,
        span,
    }
}

fn func(
    name: &str,
    _def_id: DefId,
    body: Option<HirBlock>,
    interner: &mut Interner,
    _span: radix_lexer::Span,
) -> HirFunction {
    HirFunction {
        name: interner.intern(name),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body,
        is_generator: false,
        is_kernel: false,
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    }
}

fn statement(id: u32, expr: HirExpression, span: radix_lexer::Span) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr),
        span,
    }
}

#[test]
fn arm_attached_cape_contains_then_throw() {
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let si = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::If {
            cond: Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                ty: None,
                span,
            }),
            then_block: HirBlock::simple(
                vec![statement(
                    5,
                    throw_expr(3, "error", &mut interner, span),
                    span,
                )],
                None,
                span,
            ),
            then_catch: Some(Box::new(HirCatch {
                binding_def_id: DefId(3),
                binding_name: interner.intern("err"),
                binding_ty: None,
                body: HirBlock::simple(Vec::new(), None, span),
                span,
            })),
            else_block: None,
        },
        ty: None,
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func(
                "classify",
                DefId(1),
                Some(HirBlock::simple(vec![statement(6, si, span)], None, span)),
                &mut interner,
                span,
            ))),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let failable = derive_failable_defs(&hir, None);
    assert!(
        !failable.contains(&DefId(1)),
        "then-arm throw is contained by its attached cape"
    );
}

#[test]
fn trap_suppresses_failable_call_edge() {
    use crate::HirLocal;
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let call = HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(DefId(42)),
                ty: None,
                span,
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    };
    let local = HirStatement {
        id: HirId(7),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(6),
            name: interner.intern("r"),
            ty: None,
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Trap(Box::new(HirBlock::simple(
                    vec![statement(6, call, span)],
                    None,
                    span,
                ))),
                ty: None,
                span,
            }),
            mutable: false,
            runtime_provided: false,
            await_store: None,
            size: crate::HirLocalSize::default(),
            is_await: false,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func(
                "tutum",
                DefId(1),
                Some(HirBlock::simple(vec![local], None, span)),
                &mut interner,
                span,
            ))),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let failable = derive_failable_defs(&hir, None);
    assert!(
        !failable.contains(&DefId(1)),
        "a trapped call must not make the enclosing function failable"
    );
}

#[test]
fn method_call_to_failable_method_propagates() {
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let mut types = TypeTable::new();

    let struct_def = DefId(10);
    let method_def = DefId(11);
    let caller_def = DefId(12);
    let struct_ty = types.intern(Type::Struct(struct_def));

    let method = HirMethod {
        def_id: method_def,
        func: func(
            "salte",
            method_def,
            Some(HirBlock::simple(
                vec![statement(4, throw_expr(2, "no", &mut interner, span), span)],
                None,
                span,
            )),
            &mut interner,
            span,
        ),
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span,
    };
    let receiver = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Path(DefId(99)),
        ty: Some(struct_ty),
        span,
    };
    let call = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            interner.intern("salte"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(30),
                def_id: struct_def,
                kind: HirItemKind::Struct(crate::HirStruct {
                    name: interner.intern("Ponto"),
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: vec![method],
                    implements: Vec::new(),
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(31),
                def_id: caller_def,
                kind: HirItemKind::Function(Box::new(func(
                    "caller",
                    caller_def,
                    Some(HirBlock::simple(
                        vec![statement(22, call, span)],
                        None,
                        span,
                    )),
                    &mut interner,
                    span,
                ))),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let failable = derive_failable_defs(&hir, Some(&types));
    assert!(
        failable.contains(&method_def),
        "the throwing method is failable"
    );
    assert!(
        failable.contains(&caller_def),
        "F-034: a method call to a failable method marks the caller failable"
    );

    // Without a type table there is no receiver resolution, so the edge
    // cannot form; the method itself stays failable by direct evidence.
    let failable = derive_failable_defs(&hir, None);
    assert!(failable.contains(&method_def));
    assert!(!failable.contains(&caller_def));
}

#[test]
fn locally_recovered_route_conversion_is_not_failable_while_unrecovered_and_throwing_children_are()
{
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let types = TypeTable::new();
    let string_ty = types.primitive(Primitive::String);

    let route_expr =
        |id: u32, opener: Option<HirExpression>, interner: &mut Interner| HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Route {
                route: interner.intern("host:home_dir"),
                opener: opener.map(Box::new),
            },
            ty: None,
            span,
        };
    let empty_str = |id: u32, interner: &mut Interner| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::String(interner.intern(""))),
        ty: Some(string_ty),
        span,
    };

    // 1. `call 'host:home_dir' ↦ string ⊥ ""` — locally recovered, not failable.
    let recovered_conv = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Conversion {
            source: Box::new(route_expr(11, None, &mut interner)),
            target: HirConversionTarget::Type(string_ty),
            params: Vec::new(),
            recovery: Some(Box::new(empty_str(12, &mut interner))),
            route: None,
            implicit: None,
        },
        ty: Some(string_ty),
        span,
    };

    // 2. `dst ↤ call 'host:home_dir' ⊥ ""` — locally recovered, not failable.
    let recovered_assign = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::ConversionAssign {
            target: Box::new(HirExpression {
                id: HirId(21),
                kind: HirExpressionKind::Path(DefId(90)),
                ty: Some(string_ty),
                span,
            }),
            source: Box::new(route_expr(22, None, &mut interner)),
            params: Vec::new(),
            recovery: Some(Box::new(empty_str(23, &mut interner))),
        },
        ty: Some(string_ty),
        span,
    };

    // 3. `call 'host:home_dir' ↦ string` (no recovery) — failable (`direct_ad`).
    let unrecovered_conv = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Conversion {
            source: Box::new(route_expr(31, None, &mut interner)),
            target: HirConversionTarget::Type(string_ty),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        ty: Some(string_ty),
        span,
    };

    // 4. `call 'host:home_dir' (throw "bad") ↦ string ⊥ ""` — opener throw still escapes.
    let throwing_opener_conv = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Conversion {
            source: Box::new(route_expr(
                41,
                Some(throw_expr(42, "bad", &mut interner, span)),
                &mut interner,
            )),
            target: HirConversionTarget::Type(string_ty),
            params: Vec::new(),
            recovery: Some(Box::new(empty_str(44, &mut interner))),
            route: None,
            implicit: None,
        },
        ty: Some(string_ty),
        span,
    };

    // 5. `call 'host:home_dir' ↦ string ⊥ (throw "bad")` — recovery throw still escapes.
    let throwing_recovery_conv = HirExpression {
        id: HirId(50),
        kind: HirExpressionKind::Conversion {
            source: Box::new(route_expr(51, None, &mut interner)),
            target: HirConversionTarget::Type(string_ty),
            params: Vec::new(),
            recovery: Some(Box::new(throw_expr(52, "bad", &mut interner, span))),
            route: None,
            implicit: None,
        },
        ty: Some(string_ty),
        span,
    };

    let mk_item =
        |item_id: u32, def_id: DefId, name: &str, expr: HirExpression, interner: &mut Interner| {
            HirItem {
                annotations: Vec::new(),
                id: HirId(item_id),
                def_id,
                kind: HirItemKind::Function(Box::new(func(
                    name,
                    def_id,
                    Some(HirBlock::simple(
                        vec![statement(item_id + 1, expr, span)],
                        None,
                        span,
                    )),
                    interner,
                    span,
                ))),
                span,
            }
        };

    let hir = HirModule {
        items: vec![
            mk_item(
                100,
                DefId(1),
                "recovered_conv",
                recovered_conv,
                &mut interner,
            ),
            mk_item(
                110,
                DefId(2),
                "recovered_assign",
                recovered_assign,
                &mut interner,
            ),
            mk_item(
                120,
                DefId(3),
                "unrecovered_conv",
                unrecovered_conv,
                &mut interner,
            ),
            mk_item(
                130,
                DefId(4),
                "throwing_opener",
                throwing_opener_conv,
                &mut interner,
            ),
            mk_item(
                140,
                DefId(5),
                "throwing_recovery",
                throwing_recovery_conv,
                &mut interner,
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let failable = derive_failable_defs(&hir, Some(&types));
    assert!(
        !failable.contains(&DefId(1)),
        "locally recovered `call '...' ↦ T ⊥ fallback` must not mark function failable"
    );
    assert!(
        !failable.contains(&DefId(2)),
        "locally recovered `dst ↤ call '...' ⊥ fallback` must not mark function failable"
    );
    assert!(
        failable.contains(&DefId(3)),
        "unrecovered `call '...' ↦ T` must remain failable"
    );
    assert!(
        failable.contains(&DefId(4)),
        "throw inside opener of recovered route conversion must remain failable"
    );
    assert!(
        failable.contains(&DefId(5)),
        "throw inside recovery fallback must remain failable"
    );
}
