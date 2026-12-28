//! Regression tests for generic `valor` conversions (`valor ↦ T` and `R ↦ valor`)
//! and fallible indirect/narrowed closure calls inside `do`/`catch`.

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirCatch, HirConversionTarget, HirExpression,
    HirExpressionKind, HirField, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal,
    HirMethod, HirModule, HirParam, HirParamMode, HirReceiver, HirStatement, HirStatementKind,
    HirStruct, HirTypeParam, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline, GenericParamKind};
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

fn local_stmt(
    ids: &Ids,
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: HirExpression,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::default(),
        }),
        span: span(),
    }
}

fn call_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: span(),
    }
}

fn func_sig(params: Vec<TypeId>, ret: TypeId, err: Option<TypeId>, is_capturing: bool) -> FuncSig {
    FuncSig {
        type_params: vec![],
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err,
        is_async: false,
        is_generator: false,
        is_capturing,
        is_pure: false,
        is_readonly: false,
        is_static: false,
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

fn type_param(ids: &Ids, name: radix_lexer::Symbol) -> HirTypeParam {
    HirTypeParam {
        def_id: ids.def(),
        name,
        kind: GenericParamKind::Type,
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
        span: span(),
    }
}

fn func(
    name: radix_lexer::Symbol,
    type_params: Vec<HirTypeParam>,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    err_ty: Option<TypeId>,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params,
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty,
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

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit(hir: &HirModule, interner: &Interner, types: &TypeTable) -> String {
    let codegen = RustCodegen::new_with_types(hir, interner, types);
    codegen
        .generate(hir, types, interner)
        .expect("Rust emit succeeds")
        .code
}

fn check_emitted_with_rustc(label: &str, code: &str) {
    let temp_dir = std::env::temp_dir().join(format!(
        "faber-generic-valor-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&temp_dir);
    let src_path = temp_dir.join("lib.rs");
    let out_path = temp_dir.join("lib.rlib");
    let wrapped = format!(
        r#"{code}

pub mod faber {{
    #[derive(Clone, Debug, Default)]
    pub enum Valor {{
        #[default]
        Nihil,
        Numerus(i64),
        Textus(String),
    }}

    pub trait FromValor: Sized {{
        fn from_valor(v: &Valor) -> Option<Self>;
    }}

    pub trait FaberZero {{
        fn faber_zero() -> Self;
    }}

    impl<K, V> FaberZero for std::collections::HashMap<K, V> {{
        fn faber_zero() -> Self {{ Self::new() }}
    }}

    pub enum Trap {{
        Other(&'static str),
    }}

    pub mod trap {{
        pub fn fail(msg: &str) -> ! {{
            panic!("{{msg}}")
        }}

        pub fn some<T>(value: Option<T>, trap: super::Trap) -> T {{
            match value {{
                Some(value) => value,
                None => match trap {{
                    super::Trap::Other(msg) => panic!("{{msg}}"),
                }},
            }}
        }}
    }}

    impl FromValor for Valor {{
        fn from_valor(v: &Valor) -> Option<Self> {{ Some(v.clone()) }}
    }}

    impl FromValor for i64 {{
        fn from_valor(v: &Valor) -> Option<Self> {{
            match v {{ Valor::Numerus(n) => Some(*n), _ => None }}
        }}
    }}

    impl From<i64> for Valor {{
        fn from(n: i64) -> Self {{ Valor::Numerus(n) }}
    }}

    impl From<String> for Valor {{
        fn from(s: String) -> Self {{ Valor::Textus(s) }}
    }}
}}
"#
    );
    std::fs::write(&src_path, wrapped).expect("write rustc probe source");
    let output = std::process::Command::new("rustc")
        .args(["--edition", "2024", "--crate-type", "lib", "-o"])
        .arg(&out_path)
        .arg(&src_path)
        .output()
        .expect("invoke rustc");
    let _ = std::fs::remove_dir_all(&temp_dir);
    assert!(
        output.status.success(),
        "rustc failed for {label}:\n--- emitted ---\n{code}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn generic_valor_closure_register_fn_and_unrelated_generics() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let sym_listener = interner.intern("Listener");
    let sym_handlers = interner.intern("handlers");
    let sym_register_fn = interner.intern("register_fn");
    let sym_route = interner.intern("route");
    let sym_handler = interner.intern("handler");
    let sym_wrapped = interner.intern("wrapped");
    let sym_raw = interner.intern("raw");
    let sym_input = interner.intern("input");
    let sym_out = interner.intern("out");
    let sym_err = interner.intern("err");
    let sym_invalid_arg = interner.intern("invalid_argument");
    let sym_t = interner.intern("T");
    let sym_r = interner.intern("R");
    let sym_id = interner.intern("identity");
    let sym_a = interner.intern("A");
    let sym_b = interner.intern("B");
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");

    let void_ty = types.primitive(Primitive::Void);
    let string_ty = types.primitive(Primitive::String);
    let value_ty = types.primitive(Primitive::Value);
    let t_ty = types.intern(Type::Param(sym_t));
    let r_ty = types.intern(Type::Param(sym_r));
    let a_ty = types.intern(Type::Param(sym_a));
    let b_ty = types.intern(Type::Param(sym_b));

    let fallible_handler_ty = types.intern(Type::Func(func_sig(
        vec![value_ty],
        value_ty,
        Some(string_ty),
        true,
    )));
    let user_handler_ty = types.intern(Type::Func(func_sig(vec![t_ty], r_ty, None, true)));
    let handlers_map_ty = types.intern(Type::Map(string_ty, fallible_handler_ty));

    let listener_def = ids.def();
    let listener_ty = types.intern(Type::Struct(listener_def));
    let route_def = ids.def();
    let handler_def = ids.def();
    let wrapped_def = ids.def();
    let raw_def = ids.def();
    let input_def = ids.def();
    let out_def = ids.def();
    let err_def = ids.def();

    // Inside `do { let T input ↤ raw; let R out ← handler(input); return out ↦ value }`
    let input_assign = expr(
        &ids,
        HirExpressionKind::ConversionAssign {
            target: Box::new(expr(&ids, HirExpressionKind::Path(input_def), t_ty)),
            source: Box::new(expr(&ids, HirExpressionKind::Path(raw_def), value_ty)),
            recovery: None,
            params: vec![],
        },
        t_ty,
    );
    let call_handler = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(
                &ids,
                HirExpressionKind::Path(handler_def),
                user_handler_ty,
            )),
            vec![],
            vec![call_arg(expr(
                &ids,
                HirExpressionKind::Path(input_def),
                t_ty,
            ))],
            None,
        ),
        r_ty,
    );
    let out_to_value = expr(
        &ids,
        HirExpressionKind::Conversion {
            source: Box::new(expr(&ids, HirExpressionKind::Path(out_def), r_ty)),
            target: HirConversionTarget::Type(value_ty),
            params: vec![],
            recovery: None,
            route: None,
            implicit: None,
        },
        value_ty,
    );
    let try_block = block(
        vec![
            local_stmt(&ids, input_def, sym_input, t_ty, input_assign),
            local_stmt(&ids, out_def, sym_out, r_ty, call_handler),
            HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(out_to_value)),
                span: span(),
            },
        ],
        None,
    );
    let catch_arm = Box::new(HirCatch {
        binding_def_id: err_def,
        binding_name: sym_err,
        binding_ty: Some(string_ty),
        body: block(
            vec![HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Expr(expr(
                    &ids,
                    HirExpressionKind::Throw(Box::new(expr(
                        &ids,
                        HirExpressionKind::Literal(HirLiteral::String(sym_invalid_arg)),
                        string_ty,
                    ))),
                    void_ty,
                )),
                span: span(),
            }],
            None,
        ),
        span: span(),
    });
    let closure = expr(
        &ids,
        HirExpressionKind::Closure(
            vec![param(raw_def, sym_raw, value_ty, HirParamMode::Owned)],
            Some(value_ty),
            Some(string_ty),
            Box::new(expr(
                &ids,
                HirExpressionKind::Block(block(
                    vec![HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(expr(
                            &ids,
                            HirExpressionKind::Handled {
                                body: try_block,
                                catch: catch_arm,
                            },
                            void_ty,
                        )),
                        span: span(),
                    }],
                    None,
                )),
                void_ty,
            )),
        ),
        fallible_handler_ty,
    );

    let store_handler = expr(
        &ids,
        HirExpressionKind::Assign(
            Box::new(expr(
                &ids,
                HirExpressionKind::Index(
                    Box::new(expr(
                        &ids,
                        HirExpressionKind::Field(
                            Box::new(expr(
                                &ids,
                                HirExpressionKind::Path(listener_def),
                                listener_ty,
                            )),
                            sym_handlers,
                        ),
                        handlers_map_ty,
                    )),
                    Box::new(expr(&ids, HirExpressionKind::Path(route_def), string_ty)),
                ),
                fallible_handler_ty,
            )),
            Box::new(expr(
                &ids,
                HirExpressionKind::Path(wrapped_def),
                fallible_handler_ty,
            )),
        ),
        void_ty,
    );

    let register_fn = HirMethod {
        def_id: ids.def(),
        annotations: vec![],
        receiver: HirReceiver::MutRef,
        func: func(
            sym_register_fn,
            vec![type_param(&ids, sym_t), type_param(&ids, sym_r)],
            vec![
                param(route_def, sym_route, string_ty, HirParamMode::Owned),
                param(
                    handler_def,
                    sym_handler,
                    user_handler_ty,
                    HirParamMode::Owned,
                ),
            ],
            void_ty,
            None,
            block(
                vec![
                    local_stmt(&ids, wrapped_def, sym_wrapped, fallible_handler_ty, closure),
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(store_handler),
                        span: span(),
                    },
                ],
                None,
            ),
        ),
        span: span(),
    };

    let x_def = ids.def();
    let y_def = ids.def();
    let identity_fn = HirItem {
        id: ids.hir(),
        def_id: ids.def(),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(func(
            sym_id,
            vec![type_param(&ids, sym_a), type_param(&ids, sym_b)],
            vec![
                param(x_def, sym_x, a_ty, HirParamMode::Owned),
                param(y_def, sym_y, b_ty, HirParamMode::Owned),
            ],
            a_ty,
            None,
            block(
                vec![HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(expr(
                        &ids,
                        HirExpressionKind::Path(x_def),
                        a_ty,
                    ))),
                    span: span(),
                }],
                None,
            ),
        ))),
        span: span(),
    };

    let hir = module(vec![
        HirItem {
            id: ids.hir(),
            def_id: listener_def,
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: sym_listener,
                type_params: vec![],
                fields: vec![HirField {
                    def_id: ids.def(),
                    name: sym_handlers,
                    ty: handlers_map_ty,
                    modifier: None,
                    sponte: false,
                    init: None,
                    annotations: vec![],
                    span: span(),
                }],
                methods: vec![register_fn],
                implements: vec![],
            }),
            span: span(),
        },
        identity_fn,
    ]);

    let code = emit(&hir, &interner, &types);

    let reg_idx = code.find("fn register_fn").expect("register_fn emitted");
    let id_idx = code.find("fn identity").expect("identity emitted");
    let reg_section = &code[reg_idx..];
    let id_section = &code[id_idx..id_idx + 140.min(code.len() - id_idx)];

    assert!(
        reg_section.contains("T: Clone + Default + faber::FromValor + 'static"),
        "expected FromValor + 'static bound on T:\n{code}"
    );
    assert!(
        reg_section.contains("R: Clone + Default + 'static"),
        "expected 'static bound on R captured in Rc<dyn Fn>:\n{code}"
    );
    assert!(
        reg_section.contains("where faber::Valor: From<R>"),
        "expected where faber::Valor: From<R> on register_fn:\n{code}"
    );
    assert!(
        !id_section.contains("'static"),
        "unrelated generic function must not gain 'static:\n{id_section}"
    );
    assert!(
        reg_section.contains("<T as faber::FromValor>::from_valor(&"),
        "expected FromValor::from_valor extraction for `let T input ↤ raw`:\n{code}"
    );
    assert!(
        !reg_section.contains(" as T"),
        "must not emit non-primitive `as T` cast:\n{code}"
    );
    assert!(
        reg_section.contains("break 'fac_result Err("),
        "expected FromValor failure to break to 'fac_result:\n{code}"
    );
    assert!(
        !id_section.contains("FromValor") && !id_section.contains("Valor: From"),
        "unrelated generic function must not gain valor bounds:\n{id_section}"
    );
    check_emitted_with_rustc("register_fn", &code);
}

#[test]
fn generic_valor_closure_narrowed_fallible_handler_call_in_do_catch() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let sym_listener = interner.intern("Listener");
    let sym_handlers = interner.intern("handlers");
    let sym_dispatch = interner.intern("dispatch_open");
    let sym_route = interner.intern("route");
    let sym_data = interner.intern("data");
    let sym_h = interner.intern("h");
    let sym_out = interner.intern("out");
    let sym_err = interner.intern("err");
    let sym_get = interner.intern("get");
    let sym_sink = interner.intern("sink");

    let void_ty = types.primitive(Primitive::Void);
    let string_ty = types.primitive(Primitive::String);
    let value_ty = types.primitive(Primitive::Value);
    let nil_ty = types.primitive(Primitive::None);

    let fallible_handler_ty = types.intern(Type::Func(func_sig(
        vec![value_ty],
        value_ty,
        Some(string_ty),
        true,
    )));
    let opt_handler_ty = types.intern(Type::Option(fallible_handler_ty));
    let handlers_map_ty = types.intern(Type::Map(string_ty, fallible_handler_ty));

    let listener_def = ids.def();
    let listener_ty = types.intern(Type::Struct(listener_def));
    let route_def = ids.def();
    let data_def = ids.def();
    let h_def = ids.def();
    let out_def = ids.def();
    let err_def = ids.def();
    let sink_def = ids.def();

    let map_get = expr(
        &ids,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                &ids,
                HirExpressionKind::Field(
                    Box::new(expr(
                        &ids,
                        HirExpressionKind::Path(listener_def),
                        listener_ty,
                    )),
                    sym_handlers,
                ),
                handlers_map_ty,
            )),
            sym_get,
            vec![],
            vec![call_arg(expr(
                &ids,
                HirExpressionKind::Path(route_def),
                string_ty,
            ))],
            None,
        ),
        opt_handler_ty,
    );

    let guard_if = expr(
        &ids,
        HirExpressionKind::If {
            cond: Box::new(expr(
                &ids,
                HirExpressionKind::Binary(
                    HirBinOp::Is,
                    Box::new(expr(&ids, HirExpressionKind::Path(h_def), opt_handler_ty)),
                    Box::new(expr(
                        &ids,
                        HirExpressionKind::Literal(HirLiteral::Nil),
                        nil_ty,
                    )),
                ),
                types.primitive(Primitive::Bool),
            )),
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
        void_ty,
    );

    // Narrowed call: `h` has binding_type `Option<Fn>` while `callee.ty` is `Fn`.
    let call_h = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(
                &ids,
                HirExpressionKind::Path(h_def),
                fallible_handler_ty,
            )),
            vec![],
            vec![call_arg(expr(
                &ids,
                HirExpressionKind::Path(data_def),
                value_ty,
            ))],
            None,
        ),
        value_ty,
    );
    let try_block = block(
        vec![
            local_stmt(&ids, out_def, sym_out, value_ty, call_h),
            HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Expr(expr(
                    &ids,
                    HirExpressionKind::Call(
                        Box::new(expr(
                            &ids,
                            HirExpressionKind::Path(sink_def),
                            types.intern(Type::Func(func_sig(
                                vec![value_ty],
                                void_ty,
                                None,
                                false,
                            ))),
                        )),
                        vec![],
                        vec![call_arg(expr(
                            &ids,
                            HirExpressionKind::Path(out_def),
                            value_ty,
                        ))],
                        None,
                    ),
                    void_ty,
                )),
                span: span(),
            },
        ],
        None,
    );
    let catch_arm = Box::new(HirCatch {
        binding_def_id: err_def,
        binding_name: sym_err,
        binding_ty: Some(string_ty),
        body: block(vec![], None),
        span: span(),
    });

    let dispatch = HirMethod {
        def_id: ids.def(),
        annotations: vec![],
        receiver: HirReceiver::Ref,
        func: func(
            sym_dispatch,
            vec![],
            vec![
                param(route_def, sym_route, string_ty, HirParamMode::Owned),
                param(data_def, sym_data, value_ty, HirParamMode::Owned),
            ],
            void_ty,
            None,
            block(
                vec![
                    local_stmt(&ids, h_def, sym_h, opt_handler_ty, map_get),
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(guard_if),
                        span: span(),
                    },
                    HirStatement {
                        id: ids.hir(),
                        kind: HirStatementKind::Expr(expr(
                            &ids,
                            HirExpressionKind::Handled {
                                body: try_block,
                                catch: catch_arm,
                            },
                            void_ty,
                        )),
                        span: span(),
                    },
                ],
                None,
            ),
        ),
        span: span(),
    };

    let sink_val_def = ids.def();
    let hir = module(vec![
        HirItem {
            id: ids.hir(),
            def_id: sink_def,
            annotations: vec![],
            kind: HirItemKind::Function(Box::new(func(
                sym_sink,
                vec![],
                vec![param(sink_val_def, sym_data, value_ty, HirParamMode::Owned)],
                void_ty,
                None,
                block(vec![], None),
            ))),
            span: span(),
        },
        HirItem {
            id: ids.hir(),
            def_id: listener_def,
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: sym_listener,
                type_params: vec![],
                fields: vec![HirField {
                    def_id: ids.def(),
                    name: sym_handlers,
                    ty: handlers_map_ty,
                    modifier: None,
                    sponte: false,
                    init: None,
                    annotations: vec![],
                    span: span(),
                }],
                methods: vec![dispatch],
                implements: vec![],
            }),
            span: span(),
        },
    ]);

    let code = emit(&hir, &interner, &types);
    assert!(
        code.contains("match ") && code.contains("Ok(fac_value) => fac_value"),
        "expected fallible closure call to match Result inside do/catch:\n{code}"
    );
    assert!(
        code.contains("Err(fac_err) => break 'fac_result Err(fac_err)"),
        "expected fallible closure Err to break to 'fac_result:\n{code}"
    );
    // Normalize the test-only synthetic `HashMap::get` return (missing
    // `.cloned()`) so rustc validates the emitted closure-call match itself.
    let rustc_code = code.replace(
        "Some(self.handlers.get(&p_route))",
        "self.handlers.get(&p_route).cloned()",
    );
    check_emitted_with_rustc("dispatch_open", &rustc_code);
}

#[test]
fn generic_valor_closure_field_indirect_fallible_call_and_box_impl_where() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let sym_box = interner.intern("Boxed");
    let sym_v = interner.intern("v");
    let sym_t = interner.intern("T");
    let sym_as_value = interner.intern("as_value");
    let sym_runner = interner.intern("Runner");
    let sym_cb = interner.intern("cb");
    let sym_run = interner.intern("run");
    let sym_raw = interner.intern("raw");
    let sym_out = interner.intern("out");
    let sym_err = interner.intern("err");

    let void_ty = types.primitive(Primitive::Void);
    let value_ty = types.primitive(Primitive::Value);
    let string_ty = types.primitive(Primitive::String);
    let t_ty = types.intern(Type::Param(sym_t));
    let fallible_cb_ty = types.intern(Type::Func(func_sig(
        vec![value_ty],
        value_ty,
        Some(string_ty),
        true,
    )));

    let box_def = ids.def();
    let box_ty = types.intern(Type::Struct(box_def));
    let as_value_method = HirMethod {
        def_id: ids.def(),
        annotations: vec![],
        receiver: HirReceiver::Ref,
        func: func(
            sym_as_value,
            vec![],
            vec![],
            value_ty,
            None,
            block(
                vec![HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Return(Some(expr(
                        &ids,
                        HirExpressionKind::Conversion {
                            source: Box::new(expr(
                                &ids,
                                HirExpressionKind::Field(
                                    Box::new(expr(&ids, HirExpressionKind::Path(box_def), box_ty)),
                                    sym_v,
                                ),
                                t_ty,
                            )),
                            target: HirConversionTarget::Type(value_ty),
                            params: vec![],
                            recovery: None,
                            route: None,
                            implicit: None,
                        },
                        value_ty,
                    ))),
                    span: span(),
                }],
                None,
            ),
        ),
        span: span(),
    };

    let runner_def = ids.def();
    let runner_ty = types.intern(Type::Struct(runner_def));
    let raw_def = ids.def();
    let out_def = ids.def();
    let err_def = ids.def();

    let indirect_call = expr(
        &ids,
        HirExpressionKind::Call(
            Box::new(expr(
                &ids,
                HirExpressionKind::Field(
                    Box::new(expr(&ids, HirExpressionKind::Path(runner_def), runner_ty)),
                    sym_cb,
                ),
                fallible_cb_ty,
            )),
            vec![],
            vec![call_arg(expr(
                &ids,
                HirExpressionKind::Path(raw_def),
                value_ty,
            ))],
            None,
        ),
        value_ty,
    );
    let run_method = HirMethod {
        def_id: ids.def(),
        annotations: vec![],
        receiver: HirReceiver::Ref,
        func: func(
            sym_run,
            vec![],
            vec![param(raw_def, sym_raw, value_ty, HirParamMode::Owned)],
            void_ty,
            None,
            block(
                vec![HirStatement {
                    id: ids.hir(),
                    kind: HirStatementKind::Expr(expr(
                        &ids,
                        HirExpressionKind::Handled {
                            body: block(
                                vec![local_stmt(&ids, out_def, sym_out, value_ty, indirect_call)],
                                None,
                            ),
                            catch: Box::new(HirCatch {
                                binding_def_id: err_def,
                                binding_name: sym_err,
                                binding_ty: Some(string_ty),
                                body: block(vec![], None),
                                span: span(),
                            }),
                        },
                        void_ty,
                    )),
                    span: span(),
                }],
                None,
            ),
        ),
        span: span(),
    };

    let hir = module(vec![
        HirItem {
            id: ids.hir(),
            def_id: box_def,
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: sym_box,
                type_params: vec![type_param(&ids, sym_t)],
                fields: vec![HirField {
                    def_id: ids.def(),
                    name: sym_v,
                    ty: t_ty,
                    modifier: None,
                    sponte: false,
                    init: None,
                    annotations: vec![],
                    span: span(),
                }],
                methods: vec![as_value_method],
                implements: vec![],
            }),
            span: span(),
        },
        HirItem {
            id: ids.hir(),
            def_id: runner_def,
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: sym_runner,
                type_params: vec![],
                fields: vec![HirField {
                    def_id: ids.def(),
                    name: sym_cb,
                    ty: fallible_cb_ty,
                    modifier: None,
                    sponte: false,
                    init: None,
                    annotations: vec![],
                    span: span(),
                }],
                methods: vec![run_method],
                implements: vec![],
            }),
            span: span(),
        },
    ]);

    let code = emit(&hir, &interner, &types);
    assert!(
        code.contains("impl<T: Clone> Boxed<T> where faber::Valor: From<T>"),
        "expected where faber::Valor: From<T> on generic struct impl header:\n{code}"
    );
    assert!(
        code.contains("Ok(fac_value) => fac_value")
            && code.contains("Err(fac_err) => break 'fac_result Err(fac_err)"),
        "expected field-indirect fallible closure call to propagate Result:\n{code}"
    );
    check_emitted_with_rustc("box_and_field_cb", &code);
}

#[test]
fn generic_valor_closure_register_fn_no_duplicate_from_valor_on_explicit_conversion() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();

    let sym_convert = interner.intern("unbox_and_rebox");
    let sym_raw = interner.intern("raw");
    let sym_f = interner.intern("f");
    let sym_x = interner.intern("x");
    let sym_y = interner.intern("y");
    let sym_t = interner.intern("T");
    let sym_r = interner.intern("R");

    let value_ty = types.primitive(Primitive::Value);
    let t_ty = types.intern(Type::Param(sym_t));
    let r_ty = types.intern(Type::Param(sym_r));
    let f_ty = types.intern(Type::Func(func_sig(vec![t_ty], r_ty, None, false)));

    let raw_def = ids.def();
    let f_def = ids.def();
    let x_def = ids.def();
    let y_def = ids.def();

    let body = block(
        vec![
            local_stmt(
                &ids,
                x_def,
                sym_x,
                t_ty,
                expr(
                    &ids,
                    HirExpressionKind::Conversion {
                        source: Box::new(expr(&ids, HirExpressionKind::Path(raw_def), value_ty)),
                        target: HirConversionTarget::Type(t_ty),
                        params: vec![],
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    t_ty,
                ),
            ),
            local_stmt(
                &ids,
                y_def,
                sym_y,
                r_ty,
                expr(
                    &ids,
                    HirExpressionKind::Call(
                        Box::new(expr(&ids, HirExpressionKind::Path(f_def), f_ty)),
                        vec![],
                        vec![call_arg(expr(&ids, HirExpressionKind::Path(x_def), t_ty))],
                        None,
                    ),
                    r_ty,
                ),
            ),
            HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(expr(
                    &ids,
                    HirExpressionKind::Conversion {
                        source: Box::new(expr(&ids, HirExpressionKind::Path(y_def), r_ty)),
                        target: HirConversionTarget::Type(value_ty),
                        params: vec![],
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    value_ty,
                ))),
                span: span(),
            },
        ],
        None,
    );

    let hir = module(vec![HirItem {
        id: ids.hir(),
        def_id: ids.def(),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(func(
            sym_convert,
            vec![type_param(&ids, sym_t), type_param(&ids, sym_r)],
            vec![
                param(raw_def, sym_raw, value_ty, HirParamMode::Owned),
                param(f_def, sym_f, f_ty, HirParamMode::Owned),
            ],
            value_ty,
            None,
            body,
        ))),
        span: span(),
    }]);

    let code = emit(&hir, &interner, &types);
    assert_eq!(
        code.matches("faber::FromValor").count(),
        2,
        "expected exactly one FromValor bound and one from_valor call (no duplicate bound):\n{code}"
    );
    assert!(
        code.contains("where faber::Valor: From<R>"),
        "expected where faber::Valor: From<R>:\n{code}"
    );
    check_emitted_with_rustc("unbox_and_rebox", &code);
}
