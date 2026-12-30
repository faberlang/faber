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
fn narrowed_optional_window_bounds_unwrap_before_signed_cast() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let list = types.intern(Type::Array(int));
    let range = types.intervallum(int);
    let xs = ids.def();
    let bound = ids.def();
    let input = param(xs, interner.intern("xs"), list, HirParamMode::Owned);
    let mut limit = param(bound, interner.intern("limit"), int, HirParamMode::Owned);
    limit.optional = true;
    // The parameter retains Option storage but both use sites are narrowed.
    let bound_read = || Box::new(path_expr(&ids, bound, int));
    let window = expr(
        &ids,
        range,
        HirExpressionKind::Range {
            start: bound_read(),
            end: bound_read(),
            step: None,
            implied_start: false,
            descending: false,
            kind: radix_hir::HirRangeKind::Exclusive,
            step_fact: radix_hir::HirRangeStepFact::Absent,
        },
    );
    let slice = index_expr(&ids, path_expr(&ids, xs, list), window, list);
    let hir = module_with(vec![HirItem {
        annotations: vec![],
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Function(Box::new(simple_func(
            interner.intern("slice"),
            vec![input, limit],
            list,
            vec![],
            Some(slice),
        ))),
        span: span(),
    }]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    assert_eq!(code.matches(".unwrap() as i128").count(), 2, "{code}");
    assert!(!code.contains("p_limit as i128"), "{code}");
}

fn run_rustc_harness(harness: &str) {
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
        "rustc compile failed:\n{}\nsource:\n{harness}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = std::process::Command::new(binary).output().unwrap();
    assert!(
        output.status.success(),
        "harness runtime failed:\n{}\nsource:\n{harness}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn nested_same_cell_list_index_store_evaluates_before_borrow() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let def = ids.def();
    let holder = types.intern(Type::Struct(def));
    let row = types.intern(Type::Array(int));
    let grid = types.intern(Type::Array(row));
    let holders = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let name = interner.intern("Holder");
    let rows = interner.intern("rows");
    let h = ids.def();
    let hname = interner.intern("h");
    let hs = ids.def();
    let hsname = interner.intern("hs");
    let fun = interner.intern("demo");
    // A list window of Holder causes mutable Holder fields to use shared cells.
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
    let rows_obj = || field_expr(&ids, path_expr(&ids, h, holder), rows, grid);
    let selector = index_expr(
        &ids,
        index_expr(
            &ids,
            rows_obj(),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
            row,
        ),
        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
        int,
    );
    let target = index_expr(
        &ids,
        index_expr(&ids, rows_obj(), selector, row),
        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
        int,
    );
    let store_stmt = assign_stmt(
        &ids,
        void,
        target,
        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42))),
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![field_decl(&ids, rows, grid, true)],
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
                vec![marker, store_stmt],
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
    assert_eq!(stores.len(), 1, "{code}");
    let store = stores[0];
    let borrow_mut_pos = store.find(".borrow_mut()").unwrap();
    assert!(
        store.find("let ").unwrap() < borrow_mut_pos,
        "inner selector must be hoisted before borrow_mut: {store}"
    );
    assert!(
        !store[borrow_mut_pos..].contains(".borrow()"),
        "no selector read may remain under the same-cell borrow_mut guard: {store}"
    );
    assert_eq!(store.matches(".get_mut(").count(), 2, "{store}");
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
struct Holder {{ rows: std::cell::RefCell<Vec<Vec<i64>>> }}
fn store(p_h: &Holder) {{ {store} }}
fn main() {{
    let h = Holder {{ rows: std::cell::RefCell::new(vec![vec![1, 0], vec![0, 0]]) }};
    store(&h);
    assert_eq!(h.rows.borrow()[1][0], 42);
    for bad in [-1, 2] {{
        h.rows.borrow_mut()[0][0] = bad;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store(&h))).is_err());
    }}
}}
"#
    );
    run_rustc_harness(&harness);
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
    let holders = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let name = interner.intern("Holder");
    let index_field = interner.intern("index");
    let hs = ids.def();
    let hsname = interner.intern("hs");
    let fun = interner.intern("demo");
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
    let selector = field_expr(
        &ids,
        index_expr(
            &ids,
            path_expr(&ids, hs, holders),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
            holder,
        ),
        index_field,
        int,
    );
    let target = field_expr(
        &ids,
        index_expr(&ids, path_expr(&ids, hs, holders), selector, holder),
        index_field,
        int,
    );
    let store_stmt = assign_stmt(
        &ids,
        void,
        target,
        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(42))),
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            def,
            name,
            vec![field_decl(&ids, index_field, int, true)],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![param(hs, hsname, holders, HirParamMode::Ref)],
                void,
                vec![marker, store_stmt],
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
    assert_eq!(stores.len(), 1, "{code}");
    let store = stores[0];
    let borrow_mut_pos = store.find(".borrow_mut()").unwrap();
    assert!(
        store.find("let ").unwrap() < borrow_mut_pos,
        "selector must be hoisted before borrow_mut: {store}"
    );
    assert_eq!(
        store.matches(".index").count(),
        2,
        "selector .index must appear once (hoisted) plus once for the target field: {store}"
    );
    let receiver = &store[store.rfind("; (").unwrap() + 2..];
    assert!(
        !receiver.contains(".get_mut("),
        "ref list shared-field receiver must not emit get_mut: {store}"
    );
    assert!(
        !receiver.contains(".cloned()"),
        "shared-field receiver must not clone the element: {store}"
    );
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
#[derive(Clone)]
struct Holder {{ index: std::cell::RefCell<i64> }}
fn store(p_hs: &[Holder]) {{ {store} }}
fn main() {{
    let hs = vec![
        Holder {{ index: std::cell::RefCell::new(1) }},
        Holder {{ index: std::cell::RefCell::new(0) }},
    ];
    store(&hs);
    assert_eq!(*hs[1].index.borrow(), 42);
    for bad in [-1, 2] {{
        *hs[0].index.borrow_mut() = bad;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store(&hs))).is_err());
    }}
}}
"#
    );
    run_rustc_harness(&harness);
}

#[test]
fn shared_field_through_nested_field_hoists_both_selectors() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let child_def = ids.def();
    let holder_def = ids.def();
    let child = types.intern(Type::Struct(child_def));
    let children_ty = types.intern(Type::Array(child));
    let holder = types.intern(Type::Struct(holder_def));
    let holders_ty = types.intern(Type::Array(holder));
    let range = types.intervallum(int);
    let s_child = interner.intern("Child");
    let s_holder = interner.intern("Holder");
    let s_val = interner.intern("val");
    let s_children = interner.intern("children");
    let s_sel_h = interner.intern("sel_h");
    let s_sel_c = interner.intern("sel_c");
    let hs = ids.def();
    let cs = ids.def();
    let fun = interner.intern("demo");
    let marker_h = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(index_expr(
            &ids,
            path_expr(&ids, hs, holders_ty),
            expr(&ids, range, HirExpressionKind::Literal(HirLiteral::Int(0))),
            holders_ty,
        )),
        span: span(),
    };
    let marker_c = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(index_expr(
            &ids,
            path_expr(&ids, cs, children_ty),
            expr(&ids, range, HirExpressionKind::Literal(HirLiteral::Int(0))),
            children_ty,
        )),
        span: span(),
    };
    let sel_h = field_expr(
        &ids,
        index_expr(
            &ids,
            path_expr(&ids, hs, holders_ty),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
            holder,
        ),
        s_sel_h,
        int,
    );
    let sel_c = field_expr(
        &ids,
        index_expr(
            &ids,
            path_expr(&ids, hs, holders_ty),
            expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(0))),
            holder,
        ),
        s_sel_c,
        int,
    );
    let target = field_expr(
        &ids,
        index_expr(
            &ids,
            field_expr(
                &ids,
                index_expr(&ids, path_expr(&ids, hs, holders_ty), sel_h, holder),
                s_children,
                children_ty,
            ),
            sel_c,
            child,
        ),
        s_val,
        int,
    );
    let store_stmt = assign_stmt(
        &ids,
        void,
        target,
        expr(&ids, int, HirExpressionKind::Literal(HirLiteral::Int(99))),
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            child_def,
            s_child,
            vec![field_decl(&ids, s_val, int, true)],
            vec![],
        ),
        struct_item(
            &ids,
            holder_def,
            s_holder,
            vec![
                field_decl(&ids, s_children, children_ty, false),
                field_decl(&ids, s_sel_h, int, false),
                field_decl(&ids, s_sel_c, int, false),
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
                    param(hs, interner.intern("hs"), holders_ty, HirParamMode::Ref),
                    param(cs, interner.intern("cs"), children_ty, HirParamMode::Ref),
                ],
                void,
                vec![marker_h, marker_c, store_stmt],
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
    assert_eq!(stores.len(), 1, "{code}");
    let store = stores[0];
    assert_eq!(
        store.matches(".sel_h").count(),
        1,
        "outer selector must be evaluated exactly once: {store}"
    );
    assert_eq!(
        store.matches(".sel_c").count(),
        1,
        "inner selector must be evaluated exactly once: {store}"
    );
    let receiver = &store[store.rfind("; (").unwrap() + 2..];
    assert!(
        !receiver.contains(".get_mut("),
        "ref list shared-field receiver must not emit get_mut: {store}"
    );
    assert!(
        !receiver.contains(".cloned()"),
        "shared-field receiver must not clone elements: {store}"
    );
    let harness = format!(
        r#"
mod faber {{
    #[derive(Debug)] pub enum Trap {{ ListaIndex }}
    pub mod trap {{ pub fn some<T>(x: Option<T>, _: super::Trap) -> T {{ x.expect("list index") }} }}
}}
#[derive(Clone)]
struct Child {{ val: std::cell::RefCell<i64> }}
#[derive(Clone)]
struct Holder {{ children: Vec<Child>, sel_h: i64, sel_c: i64 }}
fn store(p_hs: &[Holder]) {{ {store} }}
fn main() {{
    let hs = vec![
        Holder {{ children: vec![Child {{ val: std::cell::RefCell::new(0) }}], sel_h: 1, sel_c: 0 }},
        Holder {{ children: vec![Child {{ val: std::cell::RefCell::new(1) }}], sel_h: 0, sel_c: 0 }},
    ];
    store(&hs);
    assert_eq!(*hs[1].children[0].val.borrow(), 99);
    let bad_c = vec![
        Holder {{ children: vec![Child {{ val: std::cell::RefCell::new(0) }}], sel_h: 1, sel_c: 2 }},
        Holder {{ children: vec![Child {{ val: std::cell::RefCell::new(1) }}], sel_h: 0, sel_c: 0 }},
    ];
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store(&bad_c))).is_err());
}}
"#
    );
    run_rustc_harness(&harness);
}

#[test]
fn indexed_nullable_recursive_field_boxes_value() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let void = types.primitive(Primitive::Void);
    let node_def = ids.def();
    let node = types.intern(Type::Struct(node_def));
    let opt_node = types.option(node);
    let nodes = types.intern(Type::Array(node));
    let s_node = interner.intern("Node");
    let s_next = interner.intern("next");
    let items = ids.def();
    let idx = ids.def();
    let child = ids.def();
    let fun = interner.intern("link");
    let store_node = assign_stmt(
        &ids,
        void,
        field_expr(
            &ids,
            index_expr(
                &ids,
                path_expr(&ids, items, nodes),
                path_expr(&ids, idx, int),
                node,
            ),
            s_next,
            opt_node,
        ),
        path_expr(&ids, child, node),
    );
    let store_nil = assign_stmt(
        &ids,
        void,
        field_expr(
            &ids,
            index_expr(
                &ids,
                path_expr(&ids, items, nodes),
                path_expr(&ids, idx, int),
                node,
            ),
            s_next,
            opt_node,
        ),
        expr(&ids, opt_node, HirExpressionKind::Literal(HirLiteral::Nil)),
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            node_def,
            s_node,
            vec![field_decl(&ids, s_next, opt_node, true)],
            vec![],
        ),
        HirItem {
            annotations: vec![],
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                fun,
                vec![
                    param(items, interner.intern("items"), nodes, HirParamMode::Mut),
                    param(idx, interner.intern("idx"), int, HirParamMode::Owned),
                    param(child, interner.intern("child"), node, HirParamMode::Owned),
                ],
                void,
                vec![store_node, store_nil],
                None,
            ))),
            span: span(),
        },
    ]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    let assigns: Vec<_> = code
        .lines()
        .filter(|line| line.contains(".next ="))
        .collect();
    assert_eq!(assigns.len(), 2, "{code}");
    assert!(
        assigns[0].find("let ").unwrap() < assigns[0].find(".get_mut(").unwrap(),
        "selector must be hoisted before get_mut: {}",
        assigns[0]
    );
    assert!(
        assigns[0].contains("Some(") && assigns[0].contains("Box::new("),
        "nullable recursive field must box non-nil value: {}",
        assigns[0]
    );
    assert!(
        assigns[1].contains(".next = None"),
        "nullable recursive field must assign None for nil: {}",
        assigns[1]
    );
}
