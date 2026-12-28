//! Regression coverage for owned loop-binder call arguments.
use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirForMode, HirFunction, HirId,
    HirItem, HirItemKind, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline};
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable};
use std::cell::Cell;

struct Ids {
    next: Cell<u32>,
}

impl Ids {
    fn new() -> Self {
        Self { next: Cell::new(1) }
    }

    fn hir(&self) -> HirId {
        let id = self.next.get();
        self.next.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next.get();
        self.next.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(ids: &Ids, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock {
        statements,
        expr: tail.map(Box::new),
        span: span(),
        discipline: DoDiscipline::default(),
        breakable: None,
        end: None,
    }
}

fn param(def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        optional: false,
        sponte: false,
        mode,
        default: None,
        span: span(),
    }
}

fn func(
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    }
}

fn func_item(
    ids: &Ids,
    def_id: DefId,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id,
        kind: HirItemKind::Function(Box::new(func(name, params, ret_ty, body))),
        span: span(),
    }
}

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_module(hir: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    let codegen = RustCodegen::new_with_types(hir, interner, types);
    codegen
        .generate(hir, types, interner)
        .expect("rust codegen should succeed")
        .code
}

fn fixture(pretty: bool, later: bool) -> String {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let value = types.intern(Type::Union(vec![text, int]));
    let list = types.array(value);
    let sink = ids.def();
    let items = ids.def();
    let binder = ids.def();
    let mut params = vec![
        param(
            ids.def(),
            interner.intern("parts"),
            int,
            HirParamMode::Owned,
        ),
        param(
            ids.def(),
            interner.intern("node"),
            value,
            HirParamMode::Owned,
        ),
    ];
    if pretty {
        params.push(param(
            ids.def(),
            interner.intern("unit"),
            int,
            HirParamMode::Owned,
        ));
        params.push(param(
            ids.def(),
            interner.intern("inner"),
            int,
            HirParamMode::Owned,
        ));
    }
    let sig = types.function(FuncSig {
        type_params: vec![],
        params: params
            .iter()
            .map(|p| ParamType {
                ty: p.ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret: void,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let sink_name = interner.intern("encode");
    let sink_fn = func_item(&ids, sink, sink_name, params, void, block(vec![], None));
    let parts = ids.def();
    let unit = ids.def();
    let inner = ids.def();
    let mut args = vec![parts, binder];
    if pretty {
        args.extend([unit, inner]);
    }
    let args = args
        .into_iter()
        .map(|id| HirCallArg {
            name: None,
            expr: expr(
                &ids,
                HirExpressionKind::Path(id),
                if id == binder { value } else { int },
            ),
            spread: false,
            marker: None,
            span: span(),
        })
        .collect();
    let call = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(&ids, HirExpressionKind::Path(sink), sig)),
            vec![],
            args,
            None,
        ),
        void,
    );
    let mut stmts = vec![HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(call),
        span: span(),
    }];
    if later {
        stmts.push(HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(expr(&ids, HirExpressionKind::Path(binder), value)),
            span: span(),
        });
    }
    let loop_expr = expr(
        &ids,
        HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![],
            filum: None,
            binding: binder,
            binding_name: interner.intern("item"),
            binding_ty: Some(value),
            iter: Box::new(expr(&ids, HirExpressionKind::Path(items), list)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(stmts, None),
            mutable: false,
        },
        void,
    );
    let mut outer_params = vec![
        param(items, interner.intern("items"), list, HirParamMode::Owned),
        param(parts, interner.intern("parts"), int, HirParamMode::Owned),
    ];
    if pretty {
        outer_params.push(param(
            unit,
            interner.intern("unit"),
            int,
            HirParamMode::Owned,
        ));
        outer_params.push(param(
            inner,
            interner.intern("inner"),
            int,
            HirParamMode::Owned,
        ));
    }
    let outer_name = interner.intern("array");
    let outer = func_item(
        &ids,
        ids.def(),
        outer_name,
        outer_params,
        void,
        block(vec![], Some(loop_expr)),
    );
    emit_module(&module(vec![sink_fn, outer]), &types, &interner)
}

#[test]
fn owned_binder_call_clones_only_when_reused() {
    for pretty in [false, true] {
        let code = fixture(pretty, false);
        assert_eq!(code.matches(".clone()").count(), 1, "{code}");
        assert!(code.contains("l_item = i0.clone()"), "{code}");
        assert!(!code.contains("l_item.clone()"), "{code}");
        let code = fixture(pretty, true);
        assert_eq!(code.matches(".clone()").count(), 2, "{code}");
        assert!(code.contains("l_item.clone()"), "{code}");
    }
}

#[test]
fn hir_function_index_preserves_first_function_only() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let void = types.primitive(Primitive::Void);
    let first = interner.intern("first");
    let second = interner.intern("second");
    let later = interner.intern("later");
    let struct_name = interner.intern("Struct");
    let method_name = interner.intern("method");
    let duplicate = ids.def();
    let shared = ids.def();
    let method = ids.def();
    let struct_only = ids.def();
    let imported = ids.def();
    let make_function = |def, name| func_item(&ids, def, name, vec![], void, block(vec![], None));
    let make_struct = |def, methods| HirItem {
        annotations: vec![],
        id: ids.hir(),
        def_id: def,
        kind: HirItemKind::Struct(radix_hir::HirStruct {
            name: struct_name,
            type_params: vec![],
            fields: vec![],
            methods,
            implements: vec![],
        }),
        span: span(),
    };
    let hir = module(vec![
        make_function(duplicate, first),
        make_function(duplicate, second),
        make_struct(shared, vec![]),
        make_function(shared, later),
        make_struct(
            struct_only,
            vec![radix_hir::HirMethod {
                def_id: method,
                func: func(method_name, vec![], void, block(vec![], None)),
                annotations: vec![],
                receiver: radix_hir::HirReceiver::Ref,
                span: span(),
            }],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: imported,
            kind: HirItemKind::Import(radix_hir::HirImport {
                path: interner.intern("./provider"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![],
                selective: true,
                target: None,
            }),
            span: span(),
        },
    ]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert_eq!(codegen.hir_function(duplicate).unwrap().name, first);
    assert_eq!(codegen.hir_function(shared).unwrap().name, later);
    assert!(codegen.hir_function(struct_only).is_none());
    assert!(codegen.hir_function(method).is_none());
    assert!(codegen.hir_function(imported).is_none());
}

#[test]
fn indexed_function_calls_match_linear_lookup_and_scale() {
    fn run(n: usize) -> (usize, usize) {
        let ids = Ids::new();
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let void = types.primitive(Primitive::Void);
        let sig = types.function(FuncSig {
            type_params: vec![],
            params: vec![],
            ret: void,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        });
        let defs: Vec<_> = (0..n).map(|_| ids.def()).collect();
        let imported = ids.def();
        let mut items = vec![HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: imported,
            kind: HirItemKind::Import(radix_hir::HirImport {
                path: interner.intern("./provider"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: imported,
                    name: interner.intern("imported"),
                    alias: None,
                }],
                selective: true,
                target: None,
            }),
            span: span(),
        }];
        for (i, &def) in defs.iter().enumerate() {
            let name = interner.intern(&format!("function_{i}"));
            let statements = if i == 0 {
                (0..n)
                    .map(|j| {
                        let target = if j % 2 == 0 { defs[n - 1] } else { imported };
                        HirStatement {
                            id: ids.hir(),
                            kind: HirStatementKind::Expr(expr(
                                &ids,
                                HirExpressionKind::Call(
                                    Box::new(expr(&ids, HirExpressionKind::Path(target), sig)),
                                    vec![],
                                    vec![],
                                    None,
                                ),
                                void,
                            )),
                            span: span(),
                        }
                    })
                    .collect()
            } else {
                vec![]
            };
            items.push(func_item(
                &ids,
                def,
                name,
                vec![],
                void,
                block(statements, None),
            ));
        }
        let hir = module(items);
        let indexed = RustCodegen::new_with_types(&hir, &interner, &types);
        let linear = RustCodegen::new_with_types(&hir, &interner, &types);
        linear.linear_function_lookup.set(true);
        let a = indexed
            .generate(&hir, &types, &interner)
            .expect("indexed emission")
            .code;
        let b = linear
            .generate(&hir, &types, &interner)
            .expect("linear emission")
            .code;
        assert_eq!(a, b);
        assert!(a.contains("function_"));
        assert!(indexed.hir_function(imported).is_none());
        assert!(a.contains("imported("));
        (
            indexed.function_item_visits.get(),
            linear.function_item_visits.get(),
        )
    }
    let (indexed_n, linear_n) = run(32);
    let (indexed_2n, linear_2n) = run(64);
    assert_eq!(indexed_2n - 1, 2 * (indexed_n - 1));
    assert!(linear_2n > 3 * linear_n, "{linear_n} -> {linear_2n}");
}

#[test]
fn guarded_shaped_loop_sources_unwrap_option_carriers() {
    use radix_hir::{HirBinOp, HirLiteral};
    use radix_types::IndexExpr;

    for shape in 0..3 {
        let ids = Ids::new();
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let int = types.primitive(Primitive::Int);
        let void = types.primitive(Primitive::Void);
        let boolean = types.primitive(Primitive::Bool);
        let nil = types.primitive(Primitive::None);
        let extent = types.intern_index(IndexExpr::Literal(3));
        let dims = types.intern_index(IndexExpr::Tuple(vec![extent]));
        let source = match shape {
            0 => types.tensor_with_shape(int, dims),
            1 => types.cursor(int),
            _ => types.bounded_textus(extent),
        };
        let optional = types.option(source);
        let items = ids.def();
        let binder = ids.def();
        let condition = expr(
            &ids,
            HirExpressionKind::Binary(
                HirBinOp::Eq,
                Box::new(expr(&ids, HirExpressionKind::Path(items), optional)),
                Box::new(expr(&ids, HirExpressionKind::Literal(HirLiteral::Nil), nil)),
            ),
            boolean,
        );
        let guard = expr(
            &ids,
            HirExpressionKind::If {
                cond: Box::new(condition),
                then_block: block(
                    vec![HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Return(None),
                        span: span(),
                    }],
                    None,
                ),
                then_catch: None,
                else_block: None,
            },
            void,
        );
        let loop_expr = expr(
            &ids,
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates: vec![],
                filum: None,
                binding: binder,
                binding_name: interner.intern("item"),
                binding_ty: Some(int),
                iter: Box::new(expr(&ids, HirExpressionKind::Path(items), source)),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: block(vec![], None),
                mutable: false,
            },
            void,
        );
        let name = interner.intern("guarded");
        let items_name = interner.intern("items");
        let outer = func_item(
            &ids,
            ids.def(),
            name,
            vec![param(items, items_name, optional, HirParamMode::Owned)],
            void,
            block(
                vec![
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(guard),
                        span: span(),
                    },
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(loop_expr),
                        span: span(),
                    },
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(expr(
                            &ids,
                            HirExpressionKind::Path(items),
                            optional,
                        )),
                        span: span(),
                    },
                ],
                None,
            ),
        );
        let code = emit_module(&module(vec![outer]), &types, &interner);
        assert!(
            code.contains("p_items.clone().unwrap()"),
            "shape {shape}: {code}"
        );
        match shape {
            0 => assert!(code.contains(".index_get("), "{code}"),
            1 => assert!(code.contains("in (p_items.clone().unwrap())"), "{code}"),
            _ => assert!(code.contains(".as_scalars().iter().copied()"), "{code}"),
        }
    }
}
