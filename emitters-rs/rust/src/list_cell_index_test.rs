use super::*;

#[test]
fn shared_list_index_store_evaluates_before_borrow() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let def = ids.def();
    let holder = types.intern(Type::Struct(def));
    let list = types.intern(Type::Array(int));
    let holders = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let name = interner.intern("Holder");
    let items = interner.intern("items");
    let len = interner.intern("len");
    let h = ids.def();
    let hname = interner.intern("h");
    let fun = interner.intern("demo");
    // A list window of Holder causes mutable Holder fields to use shared cells.
    let hs = ids.def();
    let hsname = interner.intern("hs");
    let window = index_expr(
        &ids,
        path_expr(&ids, hs, holders),
        expr(&ids, range, HirExpressionKind::Literal(HirLiteral::Int(0))),
        holders,
    );
    let marker = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(window),
        span: span(),
    };
    let obj = || field_expr(&ids, path_expr(&ids, h, holder), items, list);
    let indices = [
        field_expr(&ids, path_expr(&ids, h, holder), len, int),
        index_expr(
            &ids,
            obj(),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
            int,
        ),
    ];
    let mut statements = vec![marker];
    for index in indices {
        let target = index_expr(&ids, obj(), index, int);
        let value = expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42)));
        statements.push(assign_stmt(&ids, void, target, value));
    }
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![
                field_decl(&ids, items, list, true),
                field_decl(&ids, len, int, true),
            ],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![
                    param(h, hname, holder, HirParamMode::Owned),
                    param(hs, hsname, holders, HirParamMode::Owned),
                ],
                void,
                statements,
                None,
            ))),
            span: span(),
        },
    ]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    let stores: Vec<_> = code
        .lines()
        .filter(|line| line.contains(".borrow_mut()"))
        .collect();
    assert_eq!(stores.len(), 2, "{code}");
    assert!(stores[0].contains("(*p_h.len.borrow())"), "{code}");
    for store in &stores {
        assert!(
            store.find("let ").unwrap() < store.find(".borrow_mut()").unwrap(),
            "{store}"
        );
        assert!(
            store.contains(".get_mut(") && store.contains("faber::Trap::ListaIndex"),
            "{store}"
        );
    }
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
struct Holder {{ items: std::cell::RefCell<Vec<i64>>, len: std::cell::RefCell<i64> }}
fn scalar(p_h: &Holder) {{ {} }}
fn same(p_h: &Holder) {{ {} }}
fn main() {{
    let h = Holder {{ items: std::cell::RefCell::new(vec![1, 0, 0]), len: std::cell::RefCell::new(1) }};
    scalar(&h); assert_eq!(h.items.borrow()[1], 42);
    same(&h); assert_eq!(h.items.borrow()[1], 42);
    for i in [-1, 3] {{
        *h.len.borrow_mut() = i;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scalar(&h))).is_err());
        h.items.borrow_mut()[0] = i;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| same(&h))).is_err());
    }}
}}
"#,
        stores[0], stores[1]
    );
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("probe.rs");
    let binary = dir.path().join("probe");
    std::fs::write(&input, harness).unwrap();
    let output = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = std::process::Command::new(binary).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn narrowed_optional_list_index_emits_unwrap_before_cast() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let list = types.intern(Type::Array(int));
    let list_of_lists = types.intern(Type::Array(list));
    let n = ids.def();
    let xs = ids.def();
    let rows = ids.def();
    let n_name = interner.intern("n");
    let xs_name = interner.intern("xs");
    let rows_name = interner.intern("rows");
    let fun = interner.intern("demo");
    let mut n_param = param(n, n_name, int, HirParamMode::Owned);
    n_param.optional = true;
    let local = |def, name, ty, init| HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    };
    let narrowed_index = || path_expr(&ids, n, int);
    let statements = vec![
        local(
            xs,
            xs_name,
            list,
            expr(&ids, list, HirExpressionKind::Array(vec![])),
        ),
        assign_stmt(
            &ids,
            void,
            index_expr(&ids, path_expr(&ids, xs, list), narrowed_index(), int),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42))),
        ),
        local(
            rows,
            rows_name,
            list_of_lists,
            expr(&ids, list_of_lists, HirExpressionKind::Array(vec![])),
        ),
        assign_stmt(
            &ids,
            void,
            index_expr(
                &ids,
                index_expr(
                    &ids,
                    path_expr(&ids, rows, list_of_lists),
                    narrowed_index(),
                    list,
                ),
                expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
                int,
            ),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(7))),
        ),
    ];
    let hir = module_with(vec![HirItem {
        annotations: vec![],
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Function(Box::new(simple_func(
            fun,
            vec![n_param],
            void,
            statements,
            None,
        ))),
        span: span(),
    }]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    let casts: Vec<_> = code
        .lines()
        .filter(|line| line.contains("as usize"))
        .collect();
    assert_eq!(casts.len(), 2, "{code}");
    for cast in &casts {
        assert_eq!(
            cast.matches(".unwrap()").count(),
            1,
            "narrowed index must unwrap before the usize cast: {cast}\n{code}"
        );
        assert!(
            cast.find(".unwrap()").unwrap() < cast.find("as usize").unwrap(),
            "{cast}\n{code}"
        );
    }
}

#[test]
fn nested_shared_list_selector_is_hoisted() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let list = types.intern(Type::Array(int));
    let rows_ty = types.intern(Type::Array(list));
    let def = ids.def();
    let holder = types.intern(Type::Struct(def));
    let holders = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let name = interner.intern("Holder");
    let rows_name = interner.intern("rows");
    let h = ids.def();
    let hname = interner.intern("h");
    let hs = ids.def();
    let hsname = interner.intern("hs");
    let fun = interner.intern("demo");
    let zero = || expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let rows = || field_expr(&ids, path_expr(&ids, h, holder), rows_name, rows_ty);
    let selector = index_expr(&ids, index_expr(&ids, rows(), zero(), list), zero(), int);
    let target = index_expr(&ids, index_expr(&ids, rows(), selector, list), zero(), int);
    let marker = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(index_expr(
            &ids,
            path_expr(&ids, hs, holders),
            expr(&ids, range, HirExpressionKind::Literal(HirLiteral::Int(0))),
            holders,
        )),
        span: span(),
    };
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![field_decl(&ids, rows_name, rows_ty, true)],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![
                    param(h, hname, holder, HirParamMode::Owned),
                    param(hs, hsname, holders, HirParamMode::Owned),
                ],
                void,
                vec![
                    marker,
                    assign_stmt(
                        &ids,
                        void,
                        target,
                        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42))),
                    ),
                ],
                None,
            ))),
            span: span(),
        },
    ]);
    let code = RustCodegen::new_with_types(&hir, &interner, &types)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let store = code
        .lines()
        .find(|line| line.contains(".borrow_mut()"))
        .unwrap();
    assert!(
        store.find("let ").unwrap() < store.find(".borrow_mut()").unwrap(),
        "{store}"
    );
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
struct Holder {{ rows: std::cell::RefCell<Vec<Vec<i64>>> }}
fn store(p_h: &Holder) {{ {store} }}
fn main() {{
    let h = Holder {{ rows: std::cell::RefCell::new(vec![vec![1], vec![0]]) }};
    store(&h); assert_eq!(h.rows.borrow()[1][0], 42);
    for i in [-1, 2] {{
        h.rows.borrow_mut()[0][0] = i;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store(&h))).is_err());
    }}
}}
"#
    );
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("probe.rs");
    let binary = dir.path().join("probe");
    std::fs::write(&input, harness).unwrap();
    let output = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{code}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = std::process::Command::new(binary).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn shared_field_target_hoists_same_cell_selector() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let def = ids.def();
    let holder = types.intern(Type::Struct(def));
    let list = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let name = interner.intern("Holder");
    let index = interner.intern("index");
    let shared = interner.intern("shared_field");
    let hs = ids.def();
    let hsname = interner.intern("hs");
    let fun = interner.intern("demo");
    let holders = || path_expr(&ids, hs, list);
    let zero = expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let selector = field_expr(&ids, index_expr(&ids, holders(), zero, holder), index, int);
    let target = field_expr(
        &ids,
        index_expr(&ids, holders(), selector, holder),
        shared,
        int,
    );
    let marker = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(index_expr(
            &ids,
            holders(),
            expr(&ids, range, HirExpressionKind::Literal(HirLiteral::Int(0))),
            list,
        )),
        span: span(),
    };
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![
                field_decl(&ids, index, int, true),
                field_decl(&ids, shared, int, true),
            ],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![param(hs, hsname, list, HirParamMode::Ref)],
                void,
                vec![
                    marker,
                    assign_stmt(
                        &ids,
                        void,
                        target,
                        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42))),
                    ),
                ],
                None,
            ))),
            span: span(),
        },
    ]);
    let code = RustCodegen::new_with_types(&hir, &interner, &types)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let store = code
        .lines()
        .find(|line| line.contains("borrow_mut()") && line.contains("42"))
        .unwrap();
    assert_eq!(store.matches(".index").count(), 1, "{store}");
    assert!(store.matches("let ").count() >= 2, "{store}");
    assert!(
        store.rfind("let ").unwrap() < store.find("borrow_mut()").unwrap(),
        "{store}"
    );
    assert!(
        store.contains(".get(") && !store.contains(".get_mut("),
        "{store}"
    );
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
#[derive(Clone)]
struct Holder {{ index: std::cell::RefCell<i64>, shared_field: std::cell::RefCell<i64> }}
fn store(p_hs: &[Holder]) {{ {store} }}
fn main() {{
    let hs = vec![Holder {{ index: std::cell::RefCell::new(0), shared_field: std::cell::RefCell::new(0) }}];
    store(&hs); assert_eq!(*hs[0].shared_field.borrow(), 42);
}}
"#
    );
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("probe.rs");
    let binary = dir.path().join("probe");
    std::fs::write(&input, harness).unwrap();
    let output = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{code}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        std::process::Command::new(binary)
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn indexed_nullable_recursive_field_boxes_value() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let def = ids.def();
    let node = types.intern(Type::Struct(def));
    let optional = types.intern(Type::Option(node));
    let list = types.intern(Type::Array(node));
    let name = interner.intern("Node");
    let next = interner.intern("next");
    let items = ids.def();
    let items_name = interner.intern("items");
    let i = ids.def();
    let i_name = interner.intern("i");
    let value = ids.def();
    let value_name = interner.intern("value");
    let fun = interner.intern("demo");
    let target = field_expr(
        &ids,
        index_expr(
            &ids,
            path_expr(&ids, items, list),
            path_expr(&ids, i, int),
            node,
        ),
        next,
        optional,
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![field_decl(&ids, next, optional, true)],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![
                    param(items, items_name, list, HirParamMode::Mut),
                    param(i, i_name, int, HirParamMode::Owned),
                    param(value, value_name, optional, HirParamMode::Owned),
                ],
                void,
                vec![assign_stmt(
                    &ids,
                    void,
                    target,
                    path_expr(&ids, value, optional),
                )],
                None,
            ))),
            span: span(),
        },
    ]);
    let code = RustCodegen::new_with_types(&hir, &interner, &types)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let store = code
        .lines()
        .find(|line| line.contains("get_mut(") && line.contains(".next"))
        .unwrap();
    assert!(
        store.contains("let ") && store.contains("Box::new"),
        "{store}"
    );
}
