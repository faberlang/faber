//! T2-G2: a method receiver the body uses is not followed by `_ = self`.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirMethod, HirModule, HirReceiver, HirStruct, HirTypeParam, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(id: u32, kind: HirExpressionKind, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn method(
    def_id: DefId,
    name: radix_lexer::Symbol,
    ret_ty: radix_types::TypeId,
    tail: HirExpression,
) -> HirMethod {
    HirMethod {
        def_id,
        func: HirFunction {
            cli_args: None,
            name,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(Vec::new(), Some(Box::new(tail)), span())),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
        annotations: Vec::new(),
        receiver: HirReceiver::Ref,
        span: span(),
    }
}

fn module_of(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// A contract argument Go has no carrier for (an atomic cell) fails
/// closed with `go_atomic_types_unsupported`; it is never
/// spelled `Tagged[any]`, which would loosen the bound and compile.
#[test]
fn contract_argument_without_a_go_carrier_fails_closed() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (tagged, pick, t) = (
        interner.intern("Tagged"),
        interner.intern("pick"),
        interner.intern("T"),
    );
    let (contract_def, pick_def, t_def) = (DefId(1), DefId(2), DefId(3));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let atomic = types.intern(radix_types::Type::Atomic(types.primitive(Primitive::Int)));
    let contract_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: contract_def,
        kind: HirItemKind::Struct(HirStruct {
            name: tagged,
            type_params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };
    let mut function = method(
        DefId(9),
        pick,
        t_ty,
        expr(10, HirExpressionKind::Literal(HirLiteral::Int(0)), t_ty),
    )
    .func;
    function.type_params = vec![HirTypeParam {
        domain: None,
        def_id: t_def,
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Implements(vec![radix_types::ContractRef {
            contract: contract_def,
            args: vec![atomic],
        }]),
        default: None,
    }];
    let hir = module_of(vec![
        contract_item,
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: pick_def,
            kind: HirItemKind::Function(Box::new(function)),
            span: span(),
        },
    ]);
    let result = GoCodegen::new(&hir, &types, &interner).generate(&hir, &types, &interner);
    let err = result.expect_err("an atomic contract argument must fail closed on Go");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_atomic_types_unsupported_not_yet"),
        "expected go_atomic_types_unsupported, got: {err:?}"
    );
}

#[test]
fn generic_map_key_type_param_gets_comparable_constraint() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let k = interner.intern("K");
    let v = interner.intern("V");
    let lookup = interner.intern("lookup");
    let values = interner.intern("values");
    let key = interner.intern("key");
    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let map_ty = types.intern(radix_types::Type::Map(k_ty, v_ty));
    let k_def = DefId(10);
    let v_def = DefId(11);
    let lookup_def = DefId(12);

    let mut function = method(
        DefId(13),
        lookup,
        v_ty,
        expr(20, HirExpressionKind::Literal(HirLiteral::Int(0)), v_ty),
    )
    .func;
    function.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: k_def,
            kind: radix_syntax::GenericParamKind::Type,
            name: k,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: v_def,
            kind: radix_syntax::GenericParamKind::Type,
            name: v,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    function.params = vec![
        radix_hir::HirParam {
            def_id: DefId(14),
            name: values,
            ty: map_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        radix_hir::HirParam {
            def_id: DefId(15),
            name: key,
            ty: k_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
    ];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: lookup_def,
        kind: HirItemKind::Function(Box::new(function)),
        span: span(),
    }]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit generic map lookup");
    assert!(
        output.code.contains("func lookup[K comparable, V any]("),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_through_applied_generic_type() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_name = interner.intern("Box");
    let items_name = interner.intern("items");
    let k = interner.intern("K");
    let v = interner.intern("V");
    let t = interner.intern("T");
    let u = interner.intern("U");
    let read_name = interner.intern("read");
    let b_name = interner.intern("b");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let u_ty = types.intern(radix_types::Type::Param(u));
    let map_kv = types.intern(radix_types::Type::Map(k_ty, v_ty));

    let box_def = DefId(20);
    let box_base = types.intern(radix_types::Type::Struct(box_def));
    let box_tu = types.intern(radix_types::Type::Applied(
        box_base,
        vec![
            radix_types::AppliedArg::Type(t_ty),
            radix_types::AppliedArg::Type(u_ty),
        ],
    ));

    let box_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: vec![
                HirTypeParam {
                    domain: None,
                    def_id: DefId(21),
                    kind: radix_syntax::GenericParamKind::Type,
                    name: k,
                    span: span(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
                HirTypeParam {
                    domain: None,
                    def_id: DefId(22),
                    kind: radix_syntax::GenericParamKind::Type,
                    name: v,
                    span: span(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
            ],
            fields: vec![radix_hir::HirField {
                def_id: DefId(23),
                name: items_name,
                ty: map_kv,
                sponte: false,
                modifier: None,
                init: None,
                annotations: Vec::new(),
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let mut read_fn = method(
        DefId(24),
        read_name,
        u_ty,
        expr(30, HirExpressionKind::Literal(HirLiteral::Int(0)), u_ty),
    )
    .func;
    read_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(25),
            kind: radix_syntax::GenericParamKind::Type,
            name: t,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(26),
            kind: radix_syntax::GenericParamKind::Type,
            name: u,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    read_fn.params = vec![radix_hir::HirParam {
        def_id: DefId(27),
        name: b_name,
        ty: box_tu,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let read_item = HirItem {
        annotations: Vec::new(),
        id: HirId(2),
        def_id: DefId(28),
        kind: HirItemKind::Function(Box::new(read_fn)),
        span: span(),
    };

    let hir = module_of(vec![box_item, read_item]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit generic struct and reader");
    assert!(
        output
            .code
            .contains("type Box[K comparable, V any] struct {"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("func read[T comparable, U any](p_b *Box[T, U])"),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_through_generic_function_call() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let k = interner.intern("K");
    let t = interner.intern("T");
    let x_name = interner.intern("x");
    let m_name = interner.intern("m");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let map_k_int = types.intern(radix_types::Type::Map(k_ty, int_ty));

    let inner_def = DefId(40);
    let outer_def = DefId(41);
    let inner_x_def = DefId(42);
    let outer_x_def = DefId(43);

    let local_m = radix_hir::HirStatement {
        id: HirId(50),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(44),
            name: m_name,
            ty: Some(map_k_int),
            init: None,
            mutable: false,
            is_await: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
            runtime_provided: false,
        }),
        span: span(),
    };
    let mut inner_fn = method(
        DefId(45),
        inner_name,
        int_ty,
        expr(51, HirExpressionKind::Literal(HirLiteral::Int(0)), int_ty),
    )
    .func;
    inner_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(46),
        kind: radix_syntax::GenericParamKind::Type,
        name: k,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    inner_fn.params = vec![radix_hir::HirParam {
        def_id: inner_x_def,
        name: x_name,
        ty: k_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    inner_fn.body = Some(HirBlock::simple(
        vec![local_m],
        Some(Box::new(expr(
            52,
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            int_ty,
        ))),
        span(),
    ));

    let call_inner = expr(
        53,
        HirExpressionKind::Call(
            Box::new(expr(54, HirExpressionKind::Path(inner_def), int_ty)),
            vec![t_ty],
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(55, HirExpressionKind::Path(outer_x_def), t_ty),
                span: span(),
            }],
            None,
        ),
        int_ty,
    );
    let mut outer_fn = method(DefId(47), outer_name, int_ty, call_inner).func;
    outer_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(48),
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    outer_fn.params = vec![radix_hir::HirParam {
        def_id: outer_x_def,
        name: x_name,
        ty: t_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];

    let hir = module_of(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: inner_def,
            kind: HirItemKind::Function(Box::new(inner_fn)),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: outer_def,
            kind: HirItemKind::Function(Box::new(outer_fn)),
            span: span(),
        },
    ]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit generic call chain");
    assert!(
        output.code.contains("func inner[K comparable](p_x K) int"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("func outer[T comparable](p_x T) int"),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_from_selectively_imported_function() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let t = interner.intern("T");
    let x_name = interner.intern("x");
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));

    let inner_def = DefId(140);
    let x_def = DefId(141);
    let call_expr = expr(
        150,
        HirExpressionKind::Call(
            Box::new(expr(151, HirExpressionKind::Path(inner_def), int_ty)),
            vec![t_ty],
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(152, HirExpressionKind::Path(x_def), t_ty),
                span: span(),
            }],
            None,
        ),
        int_ty,
    );
    let mut outer_fn = method(DefId(142), outer_name, int_ty, call_expr).func;
    outer_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(143),
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    outer_fn.params = vec![radix_hir::HirParam {
        def_id: x_def,
        name: x_name,
        ty: t_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(144),
        kind: HirItemKind::Function(Box::new(outer_fn)),
        span: span(),
    }]);
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(inner_def, inner_name);
    let mut imported_nominals = handroll::FxHashMap::default();
    imported_nominals.insert(inner_def, vec![true]);
    codegen.set_imported_comparable_params(imported_nominals, handroll::FxHashMap::default());
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit selectively imported generic call");
    assert!(
        output.code.contains("func outer[T comparable](p_x T) int"),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_through_inferred_generic_call() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let k = interner.intern("K");
    let t = interner.intern("T");
    let x_name = interner.intern("x");
    let m_name = interner.intern("m");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let map_k_int = types.intern(radix_types::Type::Map(k_ty, int_ty));

    let inner_def = DefId(160);
    let outer_def = DefId(161);
    let inner_x_def = DefId(162);
    let outer_x_def = DefId(163);

    let local_m = radix_hir::HirStatement {
        id: HirId(170),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(164),
            name: m_name,
            ty: Some(map_k_int),
            init: None,
            mutable: false,
            is_await: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
            runtime_provided: false,
        }),
        span: span(),
    };
    let mut inner_fn = method(
        DefId(165),
        inner_name,
        int_ty,
        expr(171, HirExpressionKind::Literal(HirLiteral::Int(0)), int_ty),
    )
    .func;
    inner_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(166),
        kind: radix_syntax::GenericParamKind::Type,
        name: k,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    inner_fn.params = vec![radix_hir::HirParam {
        def_id: inner_x_def,
        name: x_name,
        ty: k_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    inner_fn.body = Some(HirBlock::simple(
        vec![local_m],
        Some(Box::new(expr(
            172,
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            int_ty,
        ))),
        span(),
    ));

    let call_inner = expr(
        173,
        HirExpressionKind::Call(
            Box::new(expr(174, HirExpressionKind::Path(inner_def), int_ty)),
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(175, HirExpressionKind::Path(outer_x_def), t_ty),
                span: span(),
            }],
            None,
        ),
        int_ty,
    );
    let mut outer_fn = method(DefId(167), outer_name, int_ty, call_inner).func;
    outer_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(168),
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    outer_fn.params = vec![radix_hir::HirParam {
        def_id: outer_x_def,
        name: x_name,
        ty: t_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];

    let hir = module_of(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: inner_def,
            kind: HirItemKind::Function(Box::new(inner_fn)),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: outer_def,
            kind: HirItemKind::Function(Box::new(outer_fn)),
            span: span(),
        },
    ]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit inferred generic call");
    assert!(
        output.code.contains("func inner[K comparable](p_x K) int"),
        "{}",
        output.code
    );
    assert!(
        output.code.contains("func outer[T comparable](p_x T) int"),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_through_inferred_call_in_struct_method() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_name = interner.intern("Box");
    let inner_name = interner.intern("inner");
    let run_name = interner.intern("run");
    let k = interner.intern("K");
    let t = interner.intern("T");
    let x_name = interner.intern("x");
    let m_name = interner.intern("m");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let map_k_int = types.intern(radix_types::Type::Map(k_ty, int_ty));

    let inner_def = DefId(180);
    let inner_x_def = DefId(181);
    let box_def = DefId(182);
    let run_def = DefId(183);
    let run_x_def = DefId(184);

    let local_m = radix_hir::HirStatement {
        id: HirId(190),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id: DefId(185),
            name: m_name,
            ty: Some(map_k_int),
            init: None,
            mutable: false,
            is_await: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
            runtime_provided: false,
        }),
        span: span(),
    };
    let mut inner_fn = method(
        DefId(186),
        inner_name,
        int_ty,
        expr(191, HirExpressionKind::Literal(HirLiteral::Int(0)), int_ty),
    )
    .func;
    inner_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(187),
        kind: radix_syntax::GenericParamKind::Type,
        name: k,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    inner_fn.params = vec![radix_hir::HirParam {
        def_id: inner_x_def,
        name: x_name,
        ty: k_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    inner_fn.body = Some(HirBlock::simple(
        vec![local_m],
        Some(Box::new(expr(
            192,
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            int_ty,
        ))),
        span(),
    ));

    let call_inner = expr(
        193,
        HirExpressionKind::Call(
            Box::new(expr(194, HirExpressionKind::Path(inner_def), int_ty)),
            Vec::new(),
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(195, HirExpressionKind::Path(run_x_def), t_ty),
                span: span(),
            }],
            None,
        ),
        int_ty,
    );
    let mut run_method = method(run_def, run_name, int_ty, call_inner);
    run_method.func.params = vec![radix_hir::HirParam {
        def_id: run_x_def,
        name: x_name,
        ty: t_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];

    let box_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: vec![HirTypeParam {
                domain: None,
                def_id: DefId(188),
                kind: radix_syntax::GenericParamKind::Type,
                name: t,
                span: span(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: Vec::new(),
            methods: vec![run_method],
            implements: Vec::new(),
        }),
        span: span(),
    };

    let hir = module_of(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: inner_def,
            kind: HirItemKind::Function(Box::new(inner_fn)),
            span: span(),
        },
        box_item,
    ]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit inferred call in struct method");
    assert!(
        output.code.contains("type Box[T comparable] struct{}"),
        "{}",
        output.code
    );
}

#[test]
fn optional_type_arg_to_comparable_generic_does_not_constrain_pointee() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_name = interner.intern("Box");
    let items_name = interner.intern("items");
    let k = interner.intern("K");
    let v = interner.intern("V");
    let t = interner.intern("T");
    let u = interner.intern("U");
    let read_name = interner.intern("read");
    let b_name = interner.intern("b");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let opt_t_ty = types.intern(radix_types::Type::Option(t_ty));
    let u_ty = types.intern(radix_types::Type::Param(u));
    let map_kv = types.intern(radix_types::Type::Map(k_ty, v_ty));

    let box_def = DefId(60);
    let box_base = types.intern(radix_types::Type::Struct(box_def));
    let box_opt_tu = types.intern(radix_types::Type::Applied(
        box_base,
        vec![
            radix_types::AppliedArg::Type(opt_t_ty),
            radix_types::AppliedArg::Type(u_ty),
        ],
    ));

    let box_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: vec![
                HirTypeParam {
                    domain: None,
                    def_id: DefId(61),
                    kind: radix_syntax::GenericParamKind::Type,
                    name: k,
                    span: span(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
                HirTypeParam {
                    domain: None,
                    def_id: DefId(62),
                    kind: radix_syntax::GenericParamKind::Type,
                    name: v,
                    span: span(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                },
            ],
            fields: vec![radix_hir::HirField {
                def_id: DefId(63),
                name: items_name,
                ty: map_kv,
                sponte: false,
                modifier: None,
                init: None,
                annotations: Vec::new(),
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let mut read_fn = method(
        DefId(64),
        read_name,
        u_ty,
        expr(70, HirExpressionKind::Literal(HirLiteral::Int(0)), u_ty),
    )
    .func;
    read_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(65),
            kind: radix_syntax::GenericParamKind::Type,
            name: t,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(66),
            kind: radix_syntax::GenericParamKind::Type,
            name: u,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    read_fn.params = vec![radix_hir::HirParam {
        def_id: DefId(67),
        name: b_name,
        ty: box_opt_tu,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let read_item = HirItem {
        annotations: Vec::new(),
        id: HirId(2),
        def_id: DefId(68),
        kind: HirItemKind::Function(Box::new(read_fn)),
        span: span(),
    };

    let hir = module_of(vec![box_item, read_item]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit optional type arg");
    assert!(
        output
            .code
            .contains("func read[T any, U any](p_b *Box[*T, U])"),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_from_imported_generic_struct() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_name = interner.intern("Box");
    let t = interner.intern("T");
    let u = interner.intern("U");
    let read_name = interner.intern("read");
    let b_name = interner.intern("b");

    let t_ty = types.intern(radix_types::Type::Param(t));
    let u_ty = types.intern(radix_types::Type::Param(u));

    let box_def = DefId(80);
    let box_base = types.intern(radix_types::Type::Struct(box_def));
    let box_tu = types.intern(radix_types::Type::Applied(
        box_base,
        vec![
            radix_types::AppliedArg::Type(t_ty),
            radix_types::AppliedArg::Type(u_ty),
        ],
    ));

    let mut read_fn = method(
        DefId(81),
        read_name,
        u_ty,
        expr(90, HirExpressionKind::Literal(HirLiteral::Int(0)), u_ty),
    )
    .func;
    read_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(82),
            kind: radix_syntax::GenericParamKind::Type,
            name: t,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(83),
            kind: radix_syntax::GenericParamKind::Type,
            name: u,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    read_fn.params = vec![radix_hir::HirParam {
        def_id: DefId(84),
        name: b_name,
        ty: box_tu,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];

    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(85),
        kind: HirItemKind::Function(Box::new(read_fn)),
        span: span(),
    }]);
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(box_def, box_name);
    let mut imported_nominals = handroll::FxHashMap::default();
    imported_nominals.insert(box_def, vec![true, false]);
    codegen.set_imported_comparable_params(imported_nominals, handroll::FxHashMap::default());
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit imported generic struct reader");
    assert!(
        output
            .code
            .contains("func read[T comparable, U any](p_b *Box[T, U])"),
        "{}",
        output.code
    );
}

#[test]
fn optional_map_key_does_not_constrain_pointee_to_comparable() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let k = interner.intern("K");
    let v = interner.intern("V");
    let lookup = interner.intern("lookup");
    let values = interner.intern("values");
    let k_ty = types.intern(radix_types::Type::Param(k));
    let opt_k_ty = types.intern(radix_types::Type::Option(k_ty));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let map_ty = types.intern(radix_types::Type::Map(opt_k_ty, v_ty));

    let mut function = method(
        DefId(100),
        lookup,
        v_ty,
        expr(110, HirExpressionKind::Literal(HirLiteral::Int(0)), v_ty),
    )
    .func;
    function.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(101),
            kind: radix_syntax::GenericParamKind::Type,
            name: k,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(102),
            kind: radix_syntax::GenericParamKind::Type,
            name: v,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    function.params = vec![radix_hir::HirParam {
        def_id: DefId(103),
        name: values,
        ty: map_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(104),
        kind: HirItemKind::Function(Box::new(function)),
        span: span(),
    }]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit optional map key function");
    assert!(
        output.code.contains("func lookup[K any, V any]("),
        "{}",
        output.code
    );
}

#[test]
fn comparable_constraint_propagates_from_imported_generic_function() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ns_name = interner.intern("provider");
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let t = interner.intern("T");
    let x_name = interner.intern("x");
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));

    let ns_def = DefId(120);
    let x_def = DefId(121);
    let call_expr = expr(
        130,
        HirExpressionKind::Call(
            Box::new(expr(
                131,
                HirExpressionKind::Field(
                    Box::new(expr(132, HirExpressionKind::Path(ns_def), int_ty)),
                    inner_name,
                ),
                int_ty,
            )),
            vec![t_ty],
            vec![radix_hir::HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: expr(133, HirExpressionKind::Path(x_def), t_ty),
                span: span(),
            }],
            None,
        ),
        int_ty,
    );
    let mut outer_fn = method(DefId(122), outer_name, int_ty, call_expr).func;
    outer_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(123),
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    outer_fn.params = vec![radix_hir::HirParam {
        def_id: x_def,
        name: x_name,
        ty: t_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(124),
        kind: HirItemKind::Function(Box::new(outer_fn)),
        span: span(),
    }]);
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(ns_def, ns_name);
    let mut imported_funcs = handroll::FxHashMap::default();
    imported_funcs.insert((ns_def, inner_name), vec![true]);
    codegen.set_imported_comparable_params(handroll::FxHashMap::default(), imported_funcs);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit imported generic call");
    assert!(
        output.code.contains("func outer[T comparable](p_x T) int"),
        "{}",
        output.code
    );
}

#[test]
fn record_map_key_infers_comparable_for_nested_param() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let lookup_name = interner.intern("lookup");
    let k = interner.intern("K");
    let v = interner.intern("V");
    let key_field = interner.intern("key");
    let values_name = interner.intern("values");
    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let mut fields = handroll::FxHashMap::default();
    fields.insert(key_field, k_ty);
    let record_ty = types.intern(radix_types::Type::Record(fields));
    let map_ty = types.intern(radix_types::Type::Map(record_ty, v_ty));

    let mut function = method(
        DefId(140),
        lookup_name,
        int_ty,
        expr(141, HirExpressionKind::Literal(HirLiteral::Int(1)), int_ty),
    )
    .func;
    function.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(142),
            kind: radix_syntax::GenericParamKind::Type,
            name: k,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(143),
            kind: radix_syntax::GenericParamKind::Type,
            name: v,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    function.params = vec![radix_hir::HirParam {
        def_id: DefId(144),
        name: values_name,
        ty: map_ty,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(145),
        kind: HirItemKind::Function(Box::new(function)),
        span: span(),
    }]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit record map key function");
    assert!(
        output.code.contains("func lookup[K comparable, V any]("),
        "{}",
        output.code
    );
}

#[test]
fn inferred_call_with_out_of_order_named_args_propagates_comparable_to_matching_param() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let k = interner.intern("K");
    let v = interner.intern("V");
    let a = interner.intern("A");
    let b = interner.intern("B");
    let k_arg_name = interner.intern("k");
    let v_arg_name = interner.intern("v");
    let a_arg_name = interner.intern("a");
    let b_arg_name = interner.intern("b");
    let m_name = interner.intern("m");

    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let a_ty = types.intern(radix_types::Type::Param(a));
    let b_ty = types.intern(radix_types::Type::Param(b));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));
    let map_kv_ty = types.intern(radix_types::Type::Map(k_ty, v_ty));

    let inner_def = DefId(150);
    let mut inner_fn = method(
        inner_def,
        inner_name,
        int_ty,
        expr(151, HirExpressionKind::Literal(HirLiteral::Int(0)), int_ty),
    )
    .func;
    inner_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(152),
            kind: radix_syntax::GenericParamKind::Type,
            name: k,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(153),
            kind: radix_syntax::GenericParamKind::Type,
            name: v,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    inner_fn.params = vec![
        radix_hir::HirParam {
            def_id: DefId(154),
            name: k_arg_name,
            ty: k_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        radix_hir::HirParam {
            def_id: DefId(155),
            name: v_arg_name,
            ty: v_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        radix_hir::HirParam {
            def_id: DefId(156),
            name: m_name,
            ty: map_kv_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: true,
            sponte: true,
            default: None,
            span: span(),
        },
    ];

    let a_def = DefId(158);
    let b_def = DefId(159);
    let call_expr = expr(
        160,
        HirExpressionKind::Call(
            Box::new(expr(161, HirExpressionKind::Path(inner_def), int_ty)),
            Vec::new(),
            vec![
                radix_hir::HirCallArg {
                    name: Some(v_arg_name),
                    spread: false,
                    marker: None,
                    expr: expr(162, HirExpressionKind::Path(a_def), a_ty),
                    span: span(),
                },
                radix_hir::HirCallArg {
                    name: Some(k_arg_name),
                    spread: false,
                    marker: None,
                    expr: expr(163, HirExpressionKind::Path(b_def), b_ty),
                    span: span(),
                },
            ],
            None,
        ),
        int_ty,
    );
    let outer_def = DefId(164);
    let mut outer_fn = method(outer_def, outer_name, int_ty, call_expr).func;
    outer_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(165),
            kind: radix_syntax::GenericParamKind::Type,
            name: a,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(166),
            kind: radix_syntax::GenericParamKind::Type,
            name: b,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    outer_fn.params = vec![
        radix_hir::HirParam {
            def_id: a_def,
            name: a_arg_name,
            ty: a_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        radix_hir::HirParam {
            def_id: b_def,
            name: b_arg_name,
            ty: b_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
    ];

    let hir = module_of(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: inner_def,
            kind: HirItemKind::Function(Box::new(inner_fn)),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: outer_def,
            kind: HirItemKind::Function(Box::new(outer_fn)),
            span: span(),
        },
    ]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit outer function with out-of-order named args");
    assert!(
        output
            .code
            .contains("func outer[A any, B comparable](p_a A, p_b B) int"),
        "{}",
        output.code
    );
}

#[test]
fn inferred_imported_call_with_named_args_propagates_comparable() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ns_name = interner.intern("provider");
    let inner_name = interner.intern("inner");
    let outer_name = interner.intern("outer");
    let k = interner.intern("K");
    let v = interner.intern("V");
    let a = interner.intern("A");
    let b = interner.intern("B");
    let k_arg_name = interner.intern("k");
    let v_arg_name = interner.intern("v");
    let a_arg_name = interner.intern("a");
    let b_arg_name = interner.intern("b");
    let k_ty = types.intern(radix_types::Type::Param(k));
    let v_ty = types.intern(radix_types::Type::Param(v));
    let a_ty = types.intern(radix_types::Type::Param(a));
    let b_ty = types.intern(radix_types::Type::Param(b));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));

    let callee_sig_ty = types.intern(radix_types::Type::Func(radix_types::FuncSig {
        type_params: vec![
            radix_types::GenericParamDescriptor {
                domain: None,
                name: k,
                sort: radix_types::GenericParamSort::Type,
                constraint: radix_types::TypeParamConstraint::Any,
                default: None,
            },
            radix_types::GenericParamDescriptor {
                domain: None,
                name: v,
                sort: radix_types::GenericParamSort::Type,
                constraint: radix_types::TypeParamConstraint::Any,
                default: None,
            },
        ],
        params: vec![
            radix_types::ParamType {
                ty: k_ty,
                mode: radix_types::SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
            radix_types::ParamType {
                ty: v_ty,
                mode: radix_types::SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
        ],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let ns_def = DefId(170);
    let a_def = DefId(171);
    let b_def = DefId(172);
    let call_expr = expr(
        180,
        HirExpressionKind::Call(
            Box::new(expr(
                181,
                HirExpressionKind::Field(
                    Box::new(expr(182, HirExpressionKind::Path(ns_def), int_ty)),
                    inner_name,
                ),
                callee_sig_ty,
            )),
            Vec::new(),
            vec![
                radix_hir::HirCallArg {
                    name: Some(v_arg_name),
                    spread: false,
                    marker: None,
                    expr: expr(183, HirExpressionKind::Path(a_def), a_ty),
                    span: span(),
                },
                radix_hir::HirCallArg {
                    name: Some(k_arg_name),
                    spread: false,
                    marker: None,
                    expr: expr(184, HirExpressionKind::Path(b_def), b_ty),
                    span: span(),
                },
            ],
            None,
        ),
        int_ty,
    );
    let mut outer_fn = method(DefId(173), outer_name, int_ty, call_expr).func;
    outer_fn.type_params = vec![
        HirTypeParam {
            domain: None,
            def_id: DefId(174),
            kind: radix_syntax::GenericParamKind::Type,
            name: a,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
        HirTypeParam {
            domain: None,
            def_id: DefId(175),
            kind: radix_syntax::GenericParamKind::Type,
            name: b,
            span: span(),
            constraint: HirTypeParamConstraint::Any,
            default: None,
        },
    ];
    outer_fn.params = vec![
        radix_hir::HirParam {
            def_id: a_def,
            name: a_arg_name,
            ty: a_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
        radix_hir::HirParam {
            def_id: b_def,
            name: b_arg_name,
            ty: b_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        },
    ];
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(176),
        kind: HirItemKind::Function(Box::new(outer_fn)),
        span: span(),
    }]);
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(ns_def, ns_name);
    let mut imported_funcs = handroll::FxHashMap::default();
    imported_funcs.insert((ns_def, inner_name), vec![true, false]);
    codegen.set_imported_comparable_params(handroll::FxHashMap::default(), imported_funcs);
    let mut imported_param_names = handroll::FxHashMap::default();
    imported_param_names.insert((ns_def, inner_name), vec![k_arg_name, v_arg_name]);
    codegen.set_imported_function_param_names(imported_param_names, handroll::FxHashMap::default());
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit inferred imported generic call with out-of-order named args");
    assert!(
        output
            .code
            .contains("func outer[A any, B comparable](p_a A, p_b B) int"),
        "{}",
        output.code
    );
}

#[test]
fn pointer_backed_applied_map_key_does_not_constrain_type_arg() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_name = interner.intern("Box");
    let f_name = interner.intern("f");
    let k = interner.intern("K");
    let t = interner.intern("T");
    let val_name = interner.intern("val");
    let m_name = interner.intern("m");
    let k_ty = types.intern(radix_types::Type::Param(k));
    let t_ty = types.intern(radix_types::Type::Param(t));
    let int_ty = types.intern(radix_types::Type::Primitive(Primitive::Int));

    let box_def = DefId(190);
    let box_base = types.intern(radix_types::Type::Struct(box_def));
    let box_t = types.intern(radix_types::Type::Applied(
        box_base,
        vec![radix_types::AppliedArg::Type(t_ty)],
    ));
    let map_box_t = types.intern(radix_types::Type::Map(box_t, int_ty));

    let box_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: vec![HirTypeParam {
                domain: None,
                def_id: DefId(191),
                kind: radix_syntax::GenericParamKind::Type,
                name: k,
                span: span(),
                constraint: HirTypeParamConstraint::Any,
                default: None,
            }],
            fields: vec![radix_hir::HirField {
                def_id: DefId(192),
                name: val_name,
                ty: k_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    let mut f_fn = method(
        DefId(193),
        f_name,
        int_ty,
        expr(194, HirExpressionKind::Literal(HirLiteral::Int(0)), int_ty),
    )
    .func;
    f_fn.type_params = vec![HirTypeParam {
        domain: None,
        def_id: DefId(195),
        kind: radix_syntax::GenericParamKind::Type,
        name: t,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }];
    f_fn.params = vec![radix_hir::HirParam {
        def_id: DefId(196),
        name: m_name,
        ty: map_box_t,
        mode: radix_hir::HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }];
    let f_item = HirItem {
        annotations: Vec::new(),
        id: HirId(2),
        def_id: DefId(197),
        kind: HirItemKind::Function(Box::new(f_fn)),
        span: span(),
    };

    let hir = module_of(vec![box_item, f_item]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit pointer-backed applied map key function");
    assert!(
        output.code.contains("func f[T any](p_m map["),
        "{}",
        output.code
    );
}

#[test]
fn monomorphized_functions_keep_distinct_local_binding_types_for_exact_store() {
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
    let i64_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let mut interner = Interner::new();
    let f_i8_name = interner.intern("f__i8");
    let f_i64_name = interner.intern("f__i64");
    let acc_name = interner.intern("acc");

    let shared_acc_def = DefId(300);
    let make_spec = |fn_def: u32, fn_name, ty: radix_types::TypeId| -> HirItem {
        let local_stmt = radix_hir::HirStatement {
            id: HirId(fn_def + 1),
            kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                def_id: shared_acc_def,
                name: acc_name,
                ty: Some(ty),
                init: Some(expr(
                    fn_def + 2,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                    ty,
                )),
                mutable: true,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        };
        let sum = expr(
            fn_def + 3,
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add,
                Box::new(expr(
                    fn_def + 4,
                    HirExpressionKind::Path(shared_acc_def),
                    ty,
                )),
                Box::new(expr(
                    fn_def + 5,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                    ty,
                )),
            ),
            ty,
        );
        let store = expr(
            fn_def + 6,
            HirExpressionKind::Conversion {
                source: Box::new(sum),
                target: radix_hir::HirConversionTarget::Type(ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: Some(radix_hir::HirStoreSite {
                    kind: radix_hir::HirStoreKind::Assignment,
                    slot: Some(acc_name),
                    inferred_from: None,
                    inferred_text: None,
                }),
            },
            ty,
        );
        let assign_stmt = radix_hir::HirStatement {
            id: HirId(fn_def + 7),
            kind: radix_hir::HirStatementKind::Expr(expr(
                fn_def + 8,
                HirExpressionKind::Assign(
                    Box::new(expr(
                        fn_def + 9,
                        HirExpressionKind::Path(shared_acc_def),
                        ty,
                    )),
                    Box::new(store),
                ),
                ty,
            )),
            span: span(),
        };
        let mut func = method(
            DefId(fn_def),
            fn_name,
            ty,
            expr(fn_def + 10, HirExpressionKind::Path(shared_acc_def), ty),
        )
        .func;
        func.is_capturing = false;
        func.body = Some(HirBlock::simple(
            vec![local_stmt, assign_stmt],
            Some(Box::new(expr(
                fn_def + 11,
                HirExpressionKind::Path(shared_acc_def),
                ty,
            ))),
            span(),
        ));
        HirItem {
            annotations: Vec::new(),
            id: HirId(fn_def + 12),
            def_id: DefId(fn_def),
            kind: HirItemKind::Function(Box::new(func)),
            span: span(),
        }
    };

    let hir = module_of(vec![
        make_spec(400, f_i8_name, i8_ty),
        make_spec(500, f_i64_name, i64_ty),
    ]);
    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit monomorphized specializations");
    assert!(
        output.code.contains("l_acc = rt.ExactStore[int8]("),
        "expected i8 specialization to assign ExactStore[int8] directly:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("int64(rt.ExactStore[int8]("),
        "unexpected int64 wrap around ExactStore[int8]:\n{}",
        output.code
    );
}

#[test]
fn space_map_is_refused_before_field_map_emission() {
    let mut interner = Interner::new();
    let function_name = interner.intern("observe");
    let binder_name = interner.intern("point");
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let source = expr(2, HirExpressionKind::Literal(HirLiteral::Int(0)), integer);
    let map = expr(
        1,
        HirExpressionKind::MapFields {
            source: Box::new(source),
            binder: DefId(3),
            binder_name,
            additional: vec![],
            name_binding: None,
            coordinates: vec![],
            space_map: true,
            conversion: None,
            authored_body: Box::new(HirBlock::simple(Vec::new(), None, span())),
            steps: vec![],
        },
        integer,
    );
    let function = method(DefId(1), function_name, integer, map).func;
    let hir = module_of(vec![HirItem {
        annotations: Vec::new(),
        id: HirId(3),
        def_id: DefId(1),
        kind: HirItemKind::Function(Box::new(function)),
        span: span(),
    }]);
    let error = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect_err("space maps must not be lowered as field maps");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_space_map_unsupported_not_yet"),
        "{error:?}"
    );
}
